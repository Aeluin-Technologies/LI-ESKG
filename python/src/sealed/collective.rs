//! Private one-model, one-generation collective with no Python worker
//! callbacks.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use li_core::scoped::{Generation, Issuer, Kind, Ref};
use li_core::{
    ObservationEnvelope, Probability, ProviderArtifact, ProviderId, SchemaId,
};
use li_factors::admission::{
    AdmissionError, Budget, Declaration, Domain, Emission, Gate, Occurrence,
    Plan, Projection, ScopedProvider, Term,
};
use li_factors::{
    CandidateBuffer, FactorBuffer, FactorProvider, FactorTable,
    ProviderContext, ProviderError,
};
use li_runtime::sealed::collective::{Limits, SharedGate, in_memory};
use li_runtime::sealed::{
    Capabilities, Failure, Fence, Lane, SealedBatch, Status,
};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyTuple};

use super::{LocalOperation, error};
use crate::errors::value_error;

const ID: ProviderId = ProviderId(1);
const ARTIFACT: ProviderArtifact = ProviderArtifact {
    provider: ID,
    schema: SchemaId(1),
    model_version: 1,
    calibration_id: 1,
};

/// A pinned original observation and its independent innovation.
#[pyclass(frozen, skip_from_py_object, module = "licorne")]
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct LocalEvidence {
    generation: Generation,
    observation: Ref,
    root: Ref,
}

#[pymethods]
impl LocalEvidence {
    #[new]
    fn new(
        tenant: &str,
        scope: &str,
        generation: &str,
        installation: &str,
        key: &str,
        revision: &str,
        origin: &str,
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
        let record =
            Issuer::new("local", installation, "private", "observations")
                .map_err(value_error)?;
        let roots = Issuer::new("local", "roots", "private", "origins")
            .map_err(value_error)?;
        Ok(Self {
            generation,
            observation: Ref::new(
                tenant,
                record,
                Kind::Observation,
                key,
                revision,
            )
            .map_err(value_error)?,
            root: Ref::new(tenant, roots, Kind::Root, origin, revision)
                .map_err(value_error)?,
        })
    }
}

fn roster(rows: &Bound<'_, PyTuple>) -> PyResult<Vec<LocalEvidence>> {
    if !(1..=6).contains(&rows.len()) {
        return Err(error(Failure::Invalid));
    }
    rows.iter()
        .map(|item| {
            item.extract::<PyRef<'_, LocalEvidence>>()
                .map(|r| r.clone())
                .map_err(Into::into)
        })
        .collect()
}

fn project(rows: &[LocalEvidence], revision: &str) -> PyResult<Projection> {
    let first = rows.first().ok_or_else(|| error(Failure::Invalid))?;
    let scope = first.generation.scope();
    let pin = |kind| {
        Ref::new(
            scope.tenant(),
            scope.issuer().clone(),
            kind,
            "joint",
            revision,
        )
        .map_err(value_error)
    };
    let mut roots = BTreeSet::new();
    let mut keys = BTreeSet::new();
    for r in rows {
        if r.generation != first.generation ||
            !roots.insert(r.root.key()) ||
            !keys.insert((r.observation.issuer(), r.observation.key()))
        {
            return Err(error(Failure::Invalid));
        }
    }
    let mut axes: Vec<_> =
        rows.iter().map(|row| row.observation.clone()).collect();
    axes.sort();
    let origins: BTreeMap<_, _> = rows
        .iter()
        .map(|row| (row.root.clone(), row.root.clone()))
        .collect();
    let declaration = Declaration {
        provider: ID,
        axes,
        term: Term::Energy,
        model: pin(Kind::Model)?,
        roots: origins.keys().cloned().collect(),
    };
    Ok(Projection {
        generation: first.generation.clone(),
        observations: rows
            .iter()
            .map(|r| Occurrence {
                observation: r.observation.clone(),
                aliases: BTreeMap::new(),
                gate: Gate::Complete,
                birth: true,
                noise: true,
            })
            .collect(),
        relations: vec![],
        providers: BTreeMap::from([(ID, ARTIFACT)]),
        origins,
        declarations: BTreeMap::from([(pin(Kind::Factor)?, declaration)]),
    })
}

struct Joint(FactorTable);
impl Joint {
    fn parse(n: usize, weights: &Bound<'_, PyTuple>) -> PyResult<Self> {
        if weights.len() != (2..=n + 1).product::<usize>() {
            return Err(error(Failure::Invalid));
        }
        let values = weights
            .iter()
            .map(|v| Ok(v.cast_exact::<PyFloat>()?.value()))
            .collect::<PyResult<Vec<_>>>()?;
        let size = u16::try_from(n).map_err(value_error)?;
        FactorTable::new(
            (0..u32::from(size)).collect(),
            (2..=size + 1).collect(),
            values,
            vec![],
        )
        .map(Self)
        .map_err(value_error)
    }
}
impl FactorProvider for Joint {
    fn artifact(&self) -> ProviderArtifact {
        ARTIFACT
    }

    fn scoped(&self) -> Option<&dyn ScopedProvider> {
        Some(self)
    }

    fn generate_candidates(
        &self,
        _: &[ObservationEnvelope],
        _: ProviderContext,
        _: &mut CandidateBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: ID,
            code: 1,
        })
    }

    fn emit_factors(
        &self,
        _: &[ObservationEnvelope],
        _: &CandidateBuffer,
        _: ProviderContext,
        _: &mut FactorBuffer,
    ) -> Result<(), ProviderError> {
        Err(ProviderError::Provider {
            provider: ID,
            code: 1,
        })
    }
}
impl ScopedProvider for Joint {
    fn candidates(
        &self,
        _: &Generation,
        _: &Ref,
        _: usize,
    ) -> Result<Vec<Ref>, AdmissionError> {
        Ok(vec![])
    }

    fn plan(
        &self,
        g: &Generation,
        f: &Ref,
        domains: &[Domain],
    ) -> Result<Plan, AdmissionError> {
        Ok(Plan {
            generation: g.clone(),
            factor: f.clone(),
            axes: domains.to_vec(),
        })
    }

    fn emit(&self, plan: &Plan) -> Result<Emission, AdmissionError> {
        Ok(Emission {
            plan: plan.clone(),
            table: self.0.clone(),
            allowed: vec![true; self.0.log_potentials().len()],
        })
    }
}

#[derive(Clone)]
struct Live(Arc<Mutex<bool>>);
impl Fence for Live {
    fn with_access<T>(
        &self,
        _: &SealedBatch,
        action: impl FnOnce() -> T,
    ) -> Option<T> {
        let live = self.0.lock().ok()?;
        if *live { Some(action()) } else { None }
    }
}

type Worker = Lane<SharedGate<Live>>;

/// A bounded private resolver for one immutable joint energy table.
#[pyclass(frozen, module = "licorne")]
pub(crate) struct LocalCollective {
    rows: Vec<LocalEvidence>,
    live: Live,
    worker: RwLock<Option<Worker>>,
}
impl LocalCollective {
    fn access<T>(
        &self,
        f: impl FnOnce(&Worker) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        let guard = self.worker.read().map_err(|_| Failure::Closed)?;
        f(guard.as_ref().ok_or(Failure::Closed)?)
    }
}

#[pymethods]
impl LocalCollective {
    #[new]
    fn new(
        rows: &Bound<'_, PyTuple>,
        model_revision: &str,
        log_weights: &Bound<'_, PyTuple>,
        capacity: usize,
    ) -> PyResult<Self> {
        if !(1..=64).contains(&capacity) {
            return Err(error(Failure::Invalid));
        }
        let rows = roster(rows)?;
        let projection = project(&rows, model_revision)?;
        let provider = Joint::parse(rows.len(), log_weights)?;
        let live = Live(Arc::new(Mutex::new(true)));
        let limits = Limits {
            slots: capacity,
            admission: Budget {
                proposals: 0,
                labels: 27,
                cells: 5040,
                tensor_bytes: 45360,
            },
            work: 65520,
        };
        let lane = in_memory(
            projection,
            BTreeMap::from([(
                ID,
                Box::new(provider) as Box<dyn FactorProvider>,
            )]),
            limits,
            live.clone(),
        )
        .map_err(error)?;
        Ok(Self {
            rows,
            live,
            worker: RwLock::new(Some(lane)),
        })
    }

    fn submit_batch(
        &self,
        operation: NonZeroU64,
        rows: &Bound<'_, PyTuple>,
    ) -> PyResult<LocalOperation> {
        if !self.live.0.lock().is_ok_and(|live| *live) {
            return Err(error(Failure::Denied));
        }
        if roster(rows)? != self.rows {
            return Err(error(Failure::Invalid));
        }
        let generation = self
            .rows
            .first()
            .ok_or_else(|| error(Failure::Invalid))?
            .generation
            .clone();
        let batch = SealedBatch::seal(
            generation,
            operation,
            self.rows
                .iter()
                .map(|row| (row.generation.clone(), row.observation.clone()))
                .collect(),
            Capabilities::LOCAL,
        )
        .map_err(error)?;
        self.access(|lane| lane.submit_batch(batch))
            .map(LocalOperation)
            .map_err(error)
    }

    fn status(&self, op: &LocalOperation) -> PyResult<&'static str> {
        Ok(
            match self.access(|lane| lane.status(&op.0)).map_err(error)? {
                Status::Queued => "queued",
                Status::Running => "running",
                Status::Ready => "ready",
            },
        )
    }

    fn cancel(&self, op: &LocalOperation) -> PyResult<()> {
        self.access(|lane| lane.cancel(&op.0)).map_err(error)
    }

    fn await_result(
        &self,
        py: Python<'_>,
        op: &LocalOperation,
        timeout_ms: u32,
    ) -> PyResult<Vec<f64>> {
        let result = py
            .detach(|| {
                self.access(|lane| {
                    lane.await_result(
                        &op.0,
                        Duration::from_millis(timeout_ms.into()),
                    )
                })
            })
            .map_err(error)?;
        Ok(result.iter().map(Probability::value).collect())
    }

    /// Permanently refuse new operations, status and unread output.
    fn invalidate(&self) {
        if let Ok(mut live) = self.live.0.lock() {
            *live = false;
        }
    }

    /// Retire before waiting for native read leases and joining the worker.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.invalidate();
        py.detach(|| {
            let mut guard =
                self.worker.write().map_err(|_| Failure::Closed)?;
            drop(guard.take());
            Ok(())
        })
        .map_err(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn poisoned_generation_is_terminal()
    -> Result<(), Box<dyn std::error::Error>> {
        let gate = Live(Arc::new(Mutex::new(true)));
        let row = LocalEvidence::new(
            "one", "owner", "g", "source", "k", "r", "root",
        )?;
        let b = SealedBatch::seal(
            row.generation.clone(),
            NonZeroU64::MIN,
            vec![(row.generation, row.observation)],
            Capabilities::LOCAL,
        )?;
        let failed = std::panic::catch_unwind(|| {
            gate.with_access(&b, || panic!("fixture"))
        });
        assert!(failed.is_err());
        assert_eq!(gate.with_access(&b, || true), None);
        Ok(())
    }
}
