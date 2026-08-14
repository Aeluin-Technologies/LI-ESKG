//! Batch execution results and Python bindings.

use pyo3::prelude::*;

use crate::core::PyResolution;
use crate::errors::ResolutionError;

/// Native internal representation of a completed resolution batch result.
#[derive(Debug)]
pub(super) struct NativeBatchResult {
    pub(super) tenant_id: String,
    pub(super) tickets: Vec<u64>,
    pub(super) resolutions: Vec<PyResolution>,
    pub(super) evidence_commit: Option<u64>,
    pub(super) resolution_commit: Option<u64>,
    pub(super) final_version: Option<u64>,
    pub(super) error: Option<String>,
}

impl NativeBatchResult {
    /// Creates an error batch result container with the specified error
    /// message.
    pub(super) fn error(
        tenant: &str,
        tickets: Vec<u64>,
        error: impl ToString,
    ) -> Self {
        Self {
            tenant_id: tenant.to_owned(),
            tickets,
            resolutions: Vec::new(),
            evidence_commit: None,
            resolution_commit: None,
            final_version: None,
            error: Some(error.to_string()),
        }
    }
}

/// One collectively processed, tenant-attributed Rust batch.
#[pyclass(
    name = "BatchResult",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyBatchResult {
    tenant_id: String,
    tickets: Vec<u64>,
    resolutions: Vec<PyResolution>,
    evidence_commit: Option<u64>,
    resolution_commit: Option<u64>,
    final_version: Option<u64>,
    error: Option<String>,
}

impl From<NativeBatchResult> for PyBatchResult {
    fn from(result: NativeBatchResult) -> Self {
        Self {
            tenant_id: result.tenant_id,
            tickets: result.tickets,
            resolutions: result.resolutions,
            evidence_commit: result.evidence_commit,
            resolution_commit: result.resolution_commit,
            final_version: result.final_version,
            error: result.error,
        }
    }
}

#[pymethods]
impl PyBatchResult {
    #[getter]
    /// Returns the tenant owning every observation and ledger effect.
    fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    #[getter]
    /// Returns correlation tickets in batch observation order.
    fn tickets(&self) -> Vec<u64> {
        self.tickets.clone()
    }

    #[getter]
    /// Returns one posterior resolution per accepted ticket.
    fn resolutions(&self) -> Vec<PyResolution> {
        self.resolutions.clone()
    }

    #[getter]
    /// Returns the immutable evidence commit version on success.
    fn evidence_commit(&self) -> Option<u64> {
        self.evidence_commit
    }

    #[getter]
    /// Returns the inference/decision commit version on success.
    fn resolution_commit(&self) -> Option<u64> {
        self.resolution_commit
    }

    #[getter]
    /// Returns the final ledger version after materialization.
    fn final_version(&self) -> Option<u64> {
        self.final_version
    }

    #[getter]
    /// Returns the native processing error without raising it.
    fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    #[getter]
    /// Reports whether every transaction phase completed successfully.
    fn ok(&self) -> bool {
        self.error.is_none()
    }

    /// Raises `ResolutionError` when processing the batch failed.
    fn raise_for_error(&self) -> PyResult<()> {
        if let Some(error) = &self.error {
            return Err(ResolutionError::new_err(error.clone()));
        }
        Ok(())
    }
}
