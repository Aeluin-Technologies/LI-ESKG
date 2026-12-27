//! PyO3 integration boundary for the complete LI-ESKG V2 capability stack.

mod async_runtime;
mod core;
mod dependence;
mod errors;
mod general;
mod h3_provider;
mod identity;
mod independent;
mod inference;
mod key;
mod latent;
mod learning;
mod model;
mod nested;
mod partition;
mod population;
mod provider;
mod retrieval;
mod sealed;
mod stage_audit;
mod storage;
mod study;
mod subset;
mod token;
mod truth;
mod workspace;

use core::{
    PyCovariance2D, PyGeoPoint, PyObservation, PyResolution,
    PySpatialComponent, PySpatialGaussian2D,
};

use async_runtime::{PyAsyncResolver, PyBatchResult};
use errors::{QueueFullError, ResolutionError, ResolverClosedError};
use h3_provider::PyH3CandidateIndex;
use inference::{
    PyDistribution, PyFactorTable, PyScoreContribution, PySolverResult,
    PySumProductSolver,
};
use model::{PyHostGraph, PyInteroperabilityProjector};
use provider::{PyCandidate, PyProviderContext};
use pyo3::prelude::*;
use storage::PyMemoryKvBackend;
use workspace::PyHotWorkspace;

/// Registers the native `licorne` module and its validated adapters.
#[pymodule(gil_used = false)]
fn licorne(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(dependence::general_fit, module)?)?;
    module.add_function(wrap_pyfunction!(general::general_infer, module)?)?;
    module.add_function(wrap_pyfunction!(
        stage_audit::general_truth_calibrate_v1,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(truth::general_truth_v1, module)?)?;
    module.add_function(wrap_pyfunction!(
        truth::general_truth_reseat_v1,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(key::general_key_v1, module)?)?;
    module
        .add_function(wrap_pyfunction!(nested::general_nested_v1, module)?)?;
    module
        .add_function(wrap_pyfunction!(nested::general_nested_v2, module)?)?;
    module
        .add_function(wrap_pyfunction!(nested::general_nested_v3, module)?)?;
    module.add_function(wrap_pyfunction!(
        independent::general_independent_v1,
        module
    )?)?;
    module
        .add_function(wrap_pyfunction!(learning::general_learn_v1, module)?)?;
    module.add_function(wrap_pyfunction!(study::general_study_v1, module)?)?;
    module
        .add_function(wrap_pyfunction!(subset::general_subset_v1, module)?)?;
    module.add_function(wrap_pyfunction!(
        subset::general_sample_risk_v1,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        subset::general_pair_condition_v1,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        token::general_token_partition_v1,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(token::general_token_v1, module)?)?;
    module.add_function(wrap_pyfunction!(
        token::general_token_strength_v1,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(general::general_decide, module)?)?;
    module
        .add_function(wrap_pyfunction!(identity::resolve_identity, module)?)?;
    module.add_function(wrap_pyfunction!(retrieval::retrieval, module)?)?;
    module.add_function(wrap_pyfunction!(
        retrieval::indexed_retrieval,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        partition::partition_registry,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        partition::partition_review,
        module
    )?)?;
    module
        .add_function(wrap_pyfunction!(retrieval::ordered_panel, module)?)?;
    module.add_function(wrap_pyfunction!(
        population::population_sample,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(latent::latent_sample, module)?)?;
    module.add_class::<PyGeoPoint>()?;
    module.add_class::<PySpatialComponent>()?;
    module.add_class::<PyCovariance2D>()?;
    module.add_class::<PySpatialGaussian2D>()?;
    module.add_class::<PyObservation>()?;
    module.add_class::<PyResolution>()?;
    module.add_class::<PyFactorTable>()?;
    module.add_class::<PyScoreContribution>()?;
    module.add_class::<PyCandidate>()?;
    module.add_class::<PyProviderContext>()?;
    module.add_class::<PyDistribution>()?;
    module.add_class::<PySolverResult>()?;
    module.add_class::<PySumProductSolver>()?;
    module.add_class::<PyH3CandidateIndex>()?;
    module.add_class::<PyHotWorkspace>()?;
    module.add_class::<PyMemoryKvBackend>()?;
    module.add_class::<PyHostGraph>()?;
    module.add_class::<PyInteroperabilityProjector>()?;
    module.add_class::<PyBatchResult>()?;
    module.add_class::<PyAsyncResolver>()?;
    module.add_class::<sealed::collective::LocalEvidence>()?;
    module.add_class::<sealed::collective::LocalCollective>()?;
    module.add_class::<sealed::LocalLane>()?;
    module.add_class::<sealed::LocalOccurrence>()?;
    module.add_class::<sealed::LocalOperation>()?;
    module.add("QueueFullError", module.py().get_type::<QueueFullError>())?;
    module.add(
        "ResolverClosedError",
        module.py().get_type::<ResolverClosedError>(),
    )?;
    module
        .add("ResolutionError", module.py().get_type::<ResolutionError>())?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
