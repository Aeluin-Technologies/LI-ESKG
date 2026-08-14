//! Tenant runtime state management.

use std::path::PathBuf;
use std::sync::Arc;

use li_core::{
    BayesRiskPolicy, BoundaryTreatment, CommitVersion, ContentHash, LossModel,
};
use li_inference::SumProductConfig;
use li_runtime::{ResolutionRuntime, RuntimeSnapshot};
use li_workspace::{HotWorkspace, WorkerScratch};
use parking_lot::Mutex;
use pyo3::prelude::*;

use super::config::{RuntimeConfig, configuration_hash};
use super::ledger::{
    BindingLedger, NoMaterializer, NoPlanner, binding_ledger,
};
use crate::errors::{runtime_error, value_error};
use crate::provider::{PythonFactorProvider, providers_from_python};

/// Type alias for thread-safe shared tenant identifier string slices.
pub(super) type TenantId = Arc<str>;

/// Type alias for native resolution runtime bound to Python adapters.
pub(super) type NativeRuntime =
    ResolutionRuntime<BindingLedger, NoPlanner, NoMaterializer>;

/// Encapsulates isolated runtime engine state and Python factor providers per
/// tenant.
pub(super) struct TenantState {
    pub(super) runtime: Mutex<NativeRuntime>,
    pub(super) python_providers: Vec<Arc<PythonFactorProvider>>,
}

/// Constructs a new [`TenantState`] given Python factor providers and runtime
/// options.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_tenant_state(
    py: Python<'_>,
    providers: Vec<Py<PyAny>>,
    ledger_path: Option<PathBuf>,
    host_snapshot: u64,
    candidate_snapshot: u64,
    configured_hash: Option<Vec<u8>>,
    config: &RuntimeConfig,
) -> PyResult<Arc<TenantState>> {
    if providers.is_empty() {
        return Err(value_error(
            "at least one analysis provider is required per tenant",
        ));
    }
    let (providers, python_providers) = providers_from_python(py, providers)?;
    let hash = configuration_hash(&providers, configured_hash)?;
    let ledger = binding_ledger(ledger_path, config.queue_capacity)?;
    let loss = LossModel::new(4.0, 4.0, 4.0, 10.0).map_err(value_error)?;
    let runtime = ResolutionRuntime::new(
        ledger,
        NoPlanner,
        NoMaterializer,
        providers,
        RuntimeSnapshot {
            host: CommitVersion::new(host_snapshot),
            candidates: candidate_snapshot,
            configuration_hash: ContentHash::new(hash),
        },
        SumProductConfig {
            solver_version: 1,
            max_iterations: 20,
            tolerance: 1.0e-9,
            damping: 0.0,
            candidate_log_prior: config.candidate_log_prior,
            new_log_prior: config.new_log_prior,
            noise_log_prior: config.noise_log_prior,
            boundary_treatment: BoundaryTreatment::Global,
        },
        BayesRiskPolicy {
            policy_version: 1,
            loss_version: 1,
            loss,
        },
        HotWorkspace::default(),
        WorkerScratch::default(),
        config.history_capacity,
    )
    .map_err(runtime_error)?;
    Ok(Arc::new(TenantState {
        runtime: Mutex::new(runtime),
        python_providers,
    }))
}
