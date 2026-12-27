//! Diagnostic of the design before sampling. The host must authorize the
//! entire support. A diagnostic grants no decision or publication right.

use li_core::dependence::Law;
use li_core::partition::{Prior, Selection};
use li_core::population::PopulationPin;

use super::{Fallible, Invalid, Numeric};

/// Conditional on a scenario and all trajectory assignments, observations
/// assigned to trajectory h form an Ewens partition of concentration
/// theta times its base mass. Distinct trajectories cannot share a block.
/// The smallest base mass gives a ceiling for every exact pair marginal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairLimit {
    maximum: f64,
}

impl PairLimit {
    /// Floating point evaluation of the analytical upper bound. Individual
    /// sampled partitions and Monte Carlo estimates can exceed this value.
    pub fn maximum(self) -> f64 {
        self.maximum
    }

    /// Sufficient condition for every co-assignment to increase posterior
    /// risk under unconstrained symmetric Binder loss. No converse. Withhold
    /// the conclusion close to the boundary. This never selects an action.
    pub fn symmetric_binder_singletons(self) -> bool {
        self.maximum < 0.5 - 1e-10
    }
}

pub(super) fn concentration(pin: PopulationPin) -> Option<f64> {
    match pin.selection.prior {
        Prior::EwensPitman {
            theta_ppm,
            discount_ppm: 0,
        } => Some(f64::from(theta_ppm) / 1e6),
        Prior::MicroEp {
            lambda_ppm,
            discount_ppm: 0,
        } => Some(f64::from(lambda_ppm) / 1e6 * pin.n as f64),
        _ => None,
    }
}

/// Check the fixed-roster zero-discount law before any chain is run.
/// Use the normalized trajectory masses after all sparse interactions,
/// including rare scenarios. The emissions must factor by row conditional
/// on scenario and trajectory. This calculation ignores labels and guides.
/// Returns no bound for other valid population priors. Recompute whenever
/// the selection, support, scenario design or roster size changes.
///
/// # Errors
/// Rejects invalid registry selections, rosters and numerical support.
pub fn pair_limit(
    law: &Law,
    selection: Selection,
) -> Fallible<Option<PairLimit>> {
    let pin =
        PopulationPin::new(selection, law.size()).map_err(|_| Invalid)?;
    let Some(theta) = concentration(pin) else {
        return Ok(None);
    };
    let mut smallest = f64::INFINITY;
    for scenario in 0..law.scenarios() {
        for &log in law.log_prior(scenario).ok_or(Invalid)? {
            smallest = smallest.min(log);
        }
    }
    let mass = smallest.exp();
    if !(mass > 0. && mass <= 1.) {
        return Err(Numeric);
    }
    Ok(Some(PairLimit {
        maximum: 1. / (1. + theta * mass),
    }))
}
