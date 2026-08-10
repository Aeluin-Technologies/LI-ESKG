//! Dynamic Python provider boundary for modality-specific candidate pipelines.

use std::sync::Arc;

use li_core::{
    CommitVersion, HostEntityRef, IdentityId, IdentityReference,
    ObservationEnvelope, ProviderArtifact, ProviderId, SchemaId,
};
use li_factors::{
    CandidateBuffer, FactorBuffer, FactorProvider, ProviderContext,
    ProviderError,
};
use parking_lot::Mutex;
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::core::PyObservation;
use crate::inference::PyFactorTable;

const CANDIDATE_CALLBACK_ERROR: u32 = 1;
const FACTOR_CALLBACK_ERROR: u32 = 2;

pub(crate) type ProviderSet =
    (Vec<Arc<dyn FactorProvider>>, Vec<Arc<PythonFactorProvider>>);

/// Type-safe latent or authoritative-host identity candidate.
#[pyclass(name = "Candidate", frozen, module = "licorne", skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct PyCandidate {
    pub(crate) inner: IdentityReference,
}

#[pymethods]
impl PyCandidate {
    /// Creates a candidate referencing a latent identity hypothesis.
    #[staticmethod]
    fn latent(identity_id: u64) -> Self {
        Self {
            inner: IdentityReference::Latent(IdentityId(identity_id)),
        }
    }

    /// Creates a lightweight reference into an authoritative host snapshot.
    #[staticmethod]
    fn known(backend: u32, key: String, snapshot: u64) -> PyResult<Self> {
        Ok(Self {
            inner: IdentityReference::Known(
                HostEntityRef::new(backend, key, CommitVersion::new(snapshot))
                    .map_err(crate::errors::value_error)?,
            ),
        })
    }

    #[getter]
    /// Returns `latent` or `known`.
    fn kind(&self) -> &'static str {
        match self.inner {
            IdentityReference::Latent(_) => "latent",
            IdentityReference::Known(_) => "known",
        }
    }

    #[getter]
    /// Returns the latent identity identifier, when applicable.
    fn identity_id(&self) -> Option<u64> {
        match self.inner {
            IdentityReference::Latent(identity) => Some(identity.0),
            IdentityReference::Known(_) => None,
        }
    }

    #[getter]
    /// Returns the host backend code, when applicable.
    fn backend(&self) -> Option<u32> {
        match &self.inner {
            IdentityReference::Known(host) => Some(host.backend()),
            IdentityReference::Latent(_) => None,
        }
    }

    #[getter]
    /// Returns the opaque host key, when applicable.
    fn key(&self) -> Option<&str> {
        match &self.inner {
            IdentityReference::Known(host) => Some(host.key()),
            IdentityReference::Latent(_) => None,
        }
    }

    #[getter]
    /// Returns the coherent host snapshot, when applicable.
    fn snapshot(&self) -> Option<u64> {
        match &self.inner {
            IdentityReference::Known(host) => Some(host.snapshot().get()),
            IdentityReference::Latent(_) => None,
        }
    }
}

/// Coherent host and candidate-index versions supplied to one provider call.
#[pyclass(
    name = "ProviderContext",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone, Copy)]
pub struct PyProviderContext {
    host_snapshot: u64,
    candidate_snapshot: u64,
}

impl From<ProviderContext> for PyProviderContext {
    fn from(context: ProviderContext) -> Self {
        Self {
            host_snapshot: context.host_snapshot.get(),
            candidate_snapshot: context.candidate_snapshot,
        }
    }
}

#[pymethods]
impl PyProviderContext {
    #[getter]
    /// Returns the authoritative host snapshot version.
    fn host_snapshot(&self) -> u64 {
        self.host_snapshot
    }

    #[getter]
    /// Returns the provider candidate-index snapshot version.
    fn candidate_snapshot(&self) -> u64 {
        self.candidate_snapshot
    }
}

/// Runtime adapter dispatching one Python provider call per batch phase.
pub(crate) struct PythonFactorProvider {
    object: Py<PyAny>,
    artifact: ProviderArtifact,
    last_error: Mutex<Option<String>>,
}

impl std::fmt::Debug for PythonFactorProvider {
    fn fmt(
        &self,
        formatter: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        formatter
            .debug_struct("PythonFactorProvider")
            .field("artifact", &self.artifact)
            .finish_non_exhaustive()
    }
}

impl PythonFactorProvider {
    /// Validates the Python provider protocol and snapshots its provenance.
    pub(crate) fn new(py: Python<'_>, object: Py<PyAny>) -> PyResult<Self> {
        let provider = object.bind(py);
        if !provider.hasattr("generate_candidates")? ||
            !provider.hasattr("emit_factors")?
        {
            return Err(crate::errors::value_error(
                "providers must implement generate_candidates and emit_factors",
            ));
        }
        Ok(Self {
            artifact: ProviderArtifact {
                provider: ProviderId(
                    provider.getattr("provider_id")?.extract()?,
                ),
                schema: SchemaId(provider.getattr("schema_id")?.extract()?),
                model_version: provider.getattr("model_version")?.extract()?,
                calibration_id: provider
                    .getattr("calibration_id")?
                    .extract()?,
            },
            object,
            last_error: Mutex::new(None),
        })
    }

    /// Takes the most recent Python callback diagnostic, if one failed.
    pub(crate) fn take_error(&self) -> Option<String> {
        self.last_error.lock().take()
    }

    fn remember_error(&self, error: &PyErr) {
        *self.last_error.lock() = Some(error.to_string());
    }

    fn observations<'py>(
        py: Python<'py>,
        batch: &[ObservationEnvelope],
    ) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            py,
            batch.iter().cloned().map(PyObservation::from_envelope),
        )
    }

    fn candidate_groups<'py>(
        py: Python<'py>,
        candidates: &CandidateBuffer,
        batch_len: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let groups = (0..batch_len)
            .map(|index| {
                let group =
                    candidates.get(index).unwrap_or_default().iter().cloned();
                PyList::new(py, group.map(|inner| PyCandidate { inner }))
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, groups)
    }

    fn candidate_error(&self) -> ProviderError {
        ProviderError::Provider {
            provider: self.artifact.provider,
            code: CANDIDATE_CALLBACK_ERROR,
        }
    }

    fn factor_error(&self) -> ProviderError {
        ProviderError::Provider {
            provider: self.artifact.provider,
            code: FACTOR_CALLBACK_ERROR,
        }
    }
}

impl FactorProvider for PythonFactorProvider {
    fn artifact(&self) -> ProviderArtifact {
        self.artifact.clone()
    }

    fn generate_candidates(
        &self,
        batch: &[ObservationEnvelope],
        context: ProviderContext,
        output: &mut CandidateBuffer,
    ) -> Result<(), ProviderError> {
        let result = Python::attach(|py| -> PyResult<()> {
            let observations = Self::observations(py, batch)?;
            let context = Py::new(py, PyProviderContext::from(context))?;
            let returned = self.object.bind(py).call_method1(
                "generate_candidates",
                (observations, context),
            )?;
            let mut count = 0_usize;
            for (index, group) in returned.try_iter()?.enumerate() {
                if index >= batch.len() {
                    return Err(crate::errors::value_error(
                        "provider emitted more candidate groups than observations",
                    ));
                }
                let candidates = group?
                    .try_iter()?
                    .map(|item| {
                        let item = item?;
                        if let Ok(identity) = item.extract::<u64>() {
                            return Ok(IdentityReference::Latent(IdentityId(
                                identity,
                            )));
                        }
                        Ok(item
                            .extract::<PyRef<'_, PyCandidate>>()?
                            .inner
                            .clone())
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                output
                    .push_observation(index, batch.len(), candidates)
                    .map_err(crate::errors::value_error)?;
                count = count.saturating_add(1);
            }
            if count != batch.len() {
                return Err(crate::errors::value_error(format!(
                    "provider emitted {count} candidate groups for {} observations",
                    batch.len()
                )));
            }
            Ok(())
        });
        result.map_err(|error| {
            self.remember_error(&error);
            self.candidate_error()
        })
    }

    fn emit_factors(
        &self,
        batch: &[ObservationEnvelope],
        candidates: &CandidateBuffer,
        context: ProviderContext,
        output: &mut FactorBuffer,
    ) -> Result<(), ProviderError> {
        let result = Python::attach(|py| -> PyResult<()> {
            let observations = Self::observations(py, batch)?;
            let groups = Self::candidate_groups(py, candidates, batch.len())?;
            let context = Py::new(py, PyProviderContext::from(context))?;
            let returned = self.object.bind(py).call_method1(
                "emit_factors",
                (observations, groups, context),
            )?;
            for factor in returned.try_iter()? {
                let factor = factor?.extract::<PyRef<'_, PyFactorTable>>()?;
                if factor
                    .inner
                    .contributions()
                    .iter()
                    .any(|score| score.provider() != self.artifact.provider)
                {
                    return Err(crate::errors::value_error(
                        "factor contribution provider_id does not match its provider",
                    ));
                }
                output.push(factor.inner.clone());
            }
            Ok(())
        });
        result.map_err(|error| {
            self.remember_error(&error);
            self.factor_error()
        })
    }
}

/// Builds dynamic provider trait objects and retains callback diagnostics.
pub(crate) fn providers_from_python(
    py: Python<'_>,
    providers: Vec<Py<PyAny>>,
) -> PyResult<ProviderSet> {
    let mut factors = Vec::with_capacity(providers.len());
    let mut diagnostics = Vec::with_capacity(providers.len());
    for provider in providers {
        let provider = Arc::new(PythonFactorProvider::new(py, provider)?);
        factors.push(Arc::clone(&provider) as Arc<dyn FactorProvider>);
        diagnostics.push(provider);
    }
    Ok((factors, diagnostics))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_adt_rejects_empty_host_keys() {
        assert!(PyCandidate::known(1, String::new(), 0).is_err());
        assert_eq!(PyCandidate::latent(7).identity_id(), Some(7));
    }
}
