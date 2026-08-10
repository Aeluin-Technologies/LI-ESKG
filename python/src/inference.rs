//! Direct Python access to validated factor tables and Sum-Product inference.

use li_core::{
    AssociationOutcome, BoundaryTreatment, IdentityId, IdentityReference,
    ProviderId, ScoreContribution, ScoreSemantics,
};
use li_factors::{CandidateBuffer, FactorTable};
use li_inference::{SolverScratch, SumProductConfig, SumProductSolver};
use pyo3::prelude::*;
use smallvec::SmallVec;

use crate::errors::value_error;

/// Statistically typed provider score retained for durable provenance.
#[pyclass(
    name = "ScoreContribution",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyScoreContribution {
    pub(crate) inner: ScoreContribution,
}

#[pymethods]
impl PyScoreContribution {
    /// Creates a finite calibrated or probabilistically meaningful score.
    #[new]
    fn new(
        value: f64,
        semantics: &str,
        provider_id: u64,
        model_version: u64,
        calibration_id: u64,
        validity_domain: String,
    ) -> PyResult<Self> {
        let semantics = match semantics {
            "log_likelihood" => ScoreSemantics::LogLikelihood,
            "log_likelihood_ratio" => ScoreSemantics::LogLikelihoodRatio,
            "log_potential" => ScoreSemantics::LogPotential,
            "calibrated_posterior" => ScoreSemantics::CalibratedPosterior,
            _ => {
                return Err(value_error(
                    "semantics must be log_likelihood, log_likelihood_ratio, log_potential, or calibrated_posterior",
                ));
            },
        };
        Ok(Self {
            inner: ScoreContribution::new(
                value,
                semantics,
                ProviderId(provider_id),
                model_version,
                calibration_id,
                validity_domain,
            )
            .map_err(value_error)?,
        })
    }

    #[getter]
    /// Returns the validated numeric score.
    fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    /// Returns the declared statistical semantics.
    fn semantics(&self) -> &'static str {
        match self.inner.semantics() {
            ScoreSemantics::LogLikelihood => "log_likelihood",
            ScoreSemantics::LogLikelihoodRatio => "log_likelihood_ratio",
            ScoreSemantics::LogPotential => "log_potential",
            ScoreSemantics::CalibratedPosterior => "calibrated_posterior",
        }
    }

    #[getter]
    /// Returns the provider identifier.
    fn provider_id(&self) -> u64 {
        self.inner.provider().0
    }

    #[getter]
    /// Returns the provider model version.
    fn model_version(&self) -> u64 {
        self.inner.model_version()
    }

    #[getter]
    /// Returns the provider calibration artifact identifier.
    fn calibration_id(&self) -> u64 {
        self.inner.calibration_id()
    }

    #[getter]
    /// Returns the documented validity domain.
    fn validity_domain(&self) -> &str {
        self.inner.validity_domain()
    }
}

/// Validated dense factor table.
#[pyclass(
    name = "FactorTable",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyFactorTable {
    pub(crate) inner: FactorTable,
}

#[pymethods]
impl PyFactorTable {
    /// Creates a row-major log-potential table over batch-local variables.
    #[new]
    #[pyo3(signature = (
        variables,
        cardinalities,
        log_potentials,
        *,
        contributions=None
    ))]
    fn new(
        variables: Vec<u32>,
        cardinalities: Vec<u16>,
        log_potentials: Vec<f64>,
        contributions: Option<Vec<PyRef<'_, PyScoreContribution>>>,
    ) -> PyResult<Self> {
        let contributions = contributions.map_or_else(Vec::new, |items| {
            items
                .iter()
                .map(|item| item.inner.clone())
                .collect::<Vec<_>>()
        });
        Ok(Self {
            inner: FactorTable::new(
                SmallVec::from_vec(variables),
                SmallVec::from_vec(cardinalities),
                log_potentials,
                contributions,
            )
            .map_err(value_error)?,
        })
    }

    #[getter]
    /// Returns batch-local variable indexes in table order.
    fn variables(&self) -> Vec<u32> {
        self.inner.variables().to_vec()
    }

    #[getter]
    /// Returns each variable domain cardinality.
    fn cardinalities(&self) -> Vec<u16> {
        self.inner.cardinalities().to_vec()
    }

    #[getter]
    /// Returns row-major finite log potentials.
    fn log_potentials(&self) -> Vec<f64> {
        self.inner.log_potentials().to_vec()
    }

    #[getter]
    /// Returns typed score contributions retained for replay and audit.
    fn contributions(&self) -> Vec<PyScoreContribution> {
        self.inner
            .contributions()
            .iter()
            .cloned()
            .map(|inner| PyScoreContribution { inner })
            .collect()
    }
}

/// One normalized posterior distribution.
#[pyclass(
    name = "Distribution",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PyDistribution {
    entries: Vec<(String, f64)>,
}

#[pymethods]
impl PyDistribution {
    #[getter]
    /// Returns stable outcome labels paired with normalized probabilities.
    fn entries(&self) -> Vec<(String, f64)> {
        self.entries.clone()
    }

    /// Returns explicit probability mass for a label, if present.
    fn probability(&self, label: &str) -> Option<f64> {
        self.entries
            .iter()
            .find(|(candidate, _)| candidate == label)
            .map(|(_, probability)| *probability)
    }
}

/// Diagnostics returned with a solved factor graph.
#[pyclass(
    name = "SolverResult",
    frozen,
    module = "licorne",
    skip_from_py_object
)]
#[derive(Debug, Clone)]
pub struct PySolverResult {
    distributions: Vec<PyDistribution>,
    iterations: u32,
    residual: f64,
    stopping_reason: String,
    exact: bool,
}

#[pymethods]
impl PySolverResult {
    #[getter]
    /// Returns posterior distributions in input-variable order.
    fn distributions(&self) -> Vec<PyDistribution> {
        self.distributions.clone()
    }

    #[getter]
    /// Returns the number of message-passing iterations.
    fn iterations(&self) -> u32 {
        self.iterations
    }

    #[getter]
    /// Returns the final convergence residual.
    fn residual(&self) -> f64 {
        self.residual
    }

    #[getter]
    /// Returns the solver stopping-reason variant name.
    fn stopping_reason(&self) -> &str {
        &self.stopping_reason
    }

    #[getter]
    /// Reports whether the result has exact global marginal semantics.
    fn exact(&self) -> bool {
        self.exact
    }
}

/// Allocation-reusing log-domain Sum-Product solver.
#[pyclass(name = "SumProductSolver", module = "licorne")]
pub struct PySumProductSolver {
    solver: SumProductSolver,
    scratch: SolverScratch,
}

#[pymethods]
impl PySumProductSolver {
    /// Creates a solver with explicit convergence and prior configuration.
    #[new]
    #[pyo3(signature = (
        solver_version=1,
        max_iterations=20,
        tolerance=1.0e-9,
        damping=0.0,
        candidate_log_prior=0.0,
        new_log_prior=0.0,
        noise_log_prior=-4.0,
        boundary_treatment="global"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        solver_version: u64,
        max_iterations: u32,
        tolerance: f64,
        damping: f64,
        candidate_log_prior: f64,
        new_log_prior: f64,
        noise_log_prior: f64,
        boundary_treatment: &str,
    ) -> PyResult<Self> {
        let boundary_treatment = match boundary_treatment {
            "global" => BoundaryTreatment::Global,
            "exact" | "exact_boundary" => BoundaryTreatment::ExactInduced,
            "truncated" | "approximate" => {
                BoundaryTreatment::TruncatedApproximation
            },
            _ => {
                return Err(value_error(
                    "boundary_treatment must be global, exact, or truncated",
                ));
            },
        };
        let solver = SumProductSolver::new(SumProductConfig {
            solver_version,
            max_iterations,
            tolerance,
            damping,
            candidate_log_prior,
            new_log_prior,
            noise_log_prior,
            boundary_treatment,
        })
        .map_err(value_error)?;
        Ok(Self {
            solver,
            scratch: SolverScratch::default(),
        })
    }

    /// Solves candidate domains and collective factor tables without the GIL.
    fn solve(
        &mut self,
        py: Python<'_>,
        candidates: Vec<Vec<u64>>,
        factors: Vec<PyRef<'_, PyFactorTable>>,
    ) -> PyResult<PySolverResult> {
        let batch_len = candidates.len();
        let mut candidate_buffer = CandidateBuffer::with_capacity(
            batch_len,
            candidates.iter().map(Vec::len).sum(),
        );
        candidate_buffer.reset(batch_len);
        for (index, identities) in candidates.into_iter().enumerate() {
            candidate_buffer
                .push_observation(
                    index,
                    batch_len,
                    identities
                        .into_iter()
                        .map(IdentityId)
                        .map(IdentityReference::Latent),
                )
                .map_err(value_error)?;
        }
        let factor_tables: Vec<_> =
            factors.iter().map(|factor| factor.inner.clone()).collect();
        let posterior = py
            .detach(|| {
                self.solver.solve(
                    &candidate_buffer,
                    &factor_tables,
                    &mut self.scratch,
                )
            })
            .map_err(value_error)?;
        let diagnostics = posterior.diagnostics;
        let distributions = posterior
            .distributions
            .into_vec()
            .into_iter()
            .map(|distribution| PyDistribution {
                entries: distribution
                    .entries()
                    .iter()
                    .map(|entry| {
                        let label = match &entry.outcome {
                            AssociationOutcome::Identity(
                                IdentityReference::Latent(identity),
                            ) => format!("identity:{}", identity.0),
                            AssociationOutcome::Identity(
                                IdentityReference::Known(host),
                            ) => format!(
                                "known:{}:{}",
                                host.backend(),
                                host.key()
                            ),
                            AssociationOutcome::New => "new".to_owned(),
                            AssociationOutcome::Noise => "noise".to_owned(),
                        };
                        (label, entry.probability.value())
                    })
                    .collect(),
            })
            .collect();
        Ok(PySolverResult {
            distributions,
            iterations: diagnostics.iterations,
            residual: diagnostics.residual,
            stopping_reason: format!("{:?}", diagnostics.stopping_reason),
            exact: diagnostics.stopping_reason ==
                li_core::SolverStoppingReason::Exact,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_binding_preserves_shape_contract() {
        assert!(PyFactorTable::new(vec![], vec![], vec![], None).is_err());
        assert!(
            PyFactorTable::new(vec![0], vec![2], vec![0.0, -1.0], None)
                .is_ok()
        );
    }

    #[test]
    fn solver_binding_rejects_unknown_boundary_mode() {
        assert!(
            PySumProductSolver::new(
                1, 10, 1.0e-9, 0.0, 0.0, 0.0, -4.0, "unknown"
            )
            .is_err()
        );
    }
}
