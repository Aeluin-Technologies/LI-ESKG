//! Single-owner in-memory fixture for the native bounded lane.
pub(crate) mod collective;

use std::num::NonZeroU64;
use std::time::Duration;

use li_core::Probability;
use li_core::scoped::{Generation, Issuer, Kind, Ref};
use li_runtime::sealed::{
    Capabilities, Failure, Fence, Lane, Operation, Reply, SealedBatch, Status,
};
use pyo3::exceptions::PyTimeoutError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::errors::{
    QueueFullError, ResolutionError, ResolverClosedError, value_error,
};

fn error(f: Failure) -> PyErr {
    match f {
        Failure::Invalid | Failure::Unsupported | Failure::Stale => {
            value_error(f)
        },
        Failure::Timeout => PyTimeoutError::new_err(f.to_string()),
        Failure::Capacity => QueueFullError::new_err(f.to_string()),
        Failure::Closed => ResolverClosedError::new_err(f.to_string()),
        _ => ResolutionError::new_err(f.to_string()),
    }
}

struct SingleOwner;
impl Fence for SingleOwner {
    fn with_access<T>(
        &self,
        _: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        Some(action())
    }
}

/// A private handle consumable only by the issuing lane.
#[pyclass(frozen, module = "licorne")]
pub(crate) struct LocalOperation(Operation);

/// One occurrence in the local fixture's fixed workspace and collection.
#[pyclass(frozen, module = "licorne")]
pub(crate) struct LocalOccurrence {
    generation: Generation,
    record: Ref,
}

#[pymethods]
impl LocalOccurrence {
    #[getter]
    fn installation(&self) -> &str {
        self.record.issuer().parts().1
    }

    #[getter]
    fn key(&self) -> &str {
        self.record.key()
    }

    #[getter]
    fn revision(&self) -> &str {
        self.record.revision()
    }
}

fn invoke(
    py: Python<'_>,
    provider: &Py<PyAny>,
    batch: &SealedBatch,
) -> PyResult<Reply> {
    let rows = PyList::empty(py);
    for record in batch.members() {
        rows.append(Py::new(
            py,
            LocalOccurrence {
                generation: batch.generation().clone(),
                record: record.clone(),
            },
        )?)?;
    }
    let raw = provider.bind(py).call1((rows,))?;
    let answers = raw.cast_exact::<PyList>()?;
    if answers.len() != batch.members().len() {
        return Err(value_error("invalid count"));
    }
    let mut members = Vec::with_capacity(answers.len());
    for row in answers.iter() {
        let (index, value) = row.extract::<(usize, f64)>()?;
        let key = batch
            .members()
            .get(index)
            .ok_or_else(|| value_error("invalid position"))?;
        members.push((
            key.clone(),
            Probability::try_new(value).map_err(value_error)?,
        ));
    }
    Ok(Reply {
        generation: batch.generation().clone(),
        operation: batch.operation(),
        members,
    })
}

/// Trusted local callback fixture. No shared paths, principals or effects.
/// Close before interpreter shutdown. Providers must terminate and may not
/// call back into their own lane.
#[pyclass(module = "licorne")]
pub(crate) struct LocalLane {
    generation: Generation,
    lane: Option<Lane<SingleOwner>>,
}
impl LocalLane {
    fn native(&self) -> PyResult<&Lane<SingleOwner>> {
        self.lane.as_ref().ok_or_else(|| error(Failure::Closed))
    }
}
#[pymethods]
impl LocalLane {
    #[new]
    fn new(
        tenant: &str,
        scope: &str,
        generation: &str,
        capacity: usize,
        solve: Py<PyAny>,
    ) -> PyResult<Self> {
        let issuer = Issuer::new("local", "resolver", "private", "pins")
            .map_err(value_error)?;
        let generation = Generation::new(
            Ref::new(tenant, issuer.clone(), Kind::Scope, "scope", scope)
                .map_err(value_error)?,
            Ref::new(
                tenant,
                issuer,
                Kind::Generation,
                "generation",
                generation,
            )
            .map_err(value_error)?,
        )
        .map_err(value_error)?;
        let lane = Lane::start(
            generation.clone(),
            capacity,
            SingleOwner,
            move |batch, _| {
                Python::try_attach(|py| {
                    invoke(py, &solve, batch).map_err(|_| Failure::Provider)
                })
                .ok_or(Failure::Closed)?
            },
        )
        .map_err(error)?;
        Ok(Self {
            generation,
            lane: Some(lane),
        })
    }

    fn occurrence(
        &self,
        installation: &str,
        key: &str,
        revision: &str,
    ) -> PyResult<LocalOccurrence> {
        self.native()?;
        let issuer =
            Issuer::new("local", installation, "private", "observations")
                .map_err(value_error)?;
        let record = Ref::new(
            self.generation.scope().tenant(),
            issuer,
            Kind::Observation,
            key,
            revision,
        )
        .map_err(value_error)?;
        Ok(LocalOccurrence {
            generation: self.generation.clone(),
            record,
        })
    }

    fn submit_batch(
        &self,
        operation: NonZeroU64,
        rows: &Bound<'_, PyList>,
    ) -> PyResult<LocalOperation> {
        let lane = self.native()?;
        if rows.len() > Capabilities::LOCAL.max_members {
            return Err(error(Failure::Invalid));
        }
        let mut members = Vec::with_capacity(rows.len());
        for item in rows.iter() {
            let row = item.extract::<PyRef<'_, LocalOccurrence>>()?;
            members.push((row.generation.clone(), row.record.clone()));
        }
        let sealed = SealedBatch::seal(
            self.generation.clone(),
            operation,
            members,
            Capabilities::LOCAL,
        )
        .map_err(error)?;
        lane.submit_batch(sealed).map(LocalOperation).map_err(error)
    }

    fn status(&self, op: &LocalOperation) -> PyResult<&'static str> {
        Ok(match self.native()?.status(&op.0).map_err(error)? {
            Status::Queued => "queued",
            Status::Running => "running",
            Status::Ready => "ready",
        })
    }

    fn cancel(&self, op: &LocalOperation) -> PyResult<()> {
        self.native()?.cancel(&op.0).map_err(error)
    }

    /// Synchronous wait with the interpreter released. A timeout is retryable.
    fn await_result(
        &self,
        py: Python<'_>,
        op: &LocalOperation,
        timeout_ms: u32,
    ) -> PyResult<Vec<f64>> {
        let lane = self.native()?;
        let result = py
            .detach(|| {
                lane.await_result(
                    &op.0,
                    Duration::from_millis(timeout_ms.into()),
                )
            })
            .map_err(error)?;
        Ok(result.iter().map(Probability::value).collect())
    }

    fn close(&mut self, py: Python<'_>) {
        let lane = self.lane.take();
        py.detach(move || drop(lane));
    }
}
impl Drop for LocalLane {
    fn drop(&mut self) {
        if self.lane.is_some() {
            Python::try_attach(|py| self.close(py));
        }
    }
}
