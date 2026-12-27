//! Exact finite trajectory laws with one shared population scenario.
//!
//! The partition prior, candidate mechanism and decisions live outside this
//! module. A numerical law alone confers no data or publication authority.

mod fit;
mod score;
pub mod wire;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use self::fit::{Fit, Training};
use crate::channels;

const MAX_ROWS: usize = 4096;
const MAX_STATES: usize = 64;
const MAX_SCENARIOS: usize = 4;

/// Sanitized refusal. No values, identifiers or channel payloads are echoed.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum ModelError {
    /// Dimensions, references or model structure are invalid.
    #[error("invalid trajectory design")]
    Design,
    /// The mass function is invalid or cannot be represented.
    #[error("unsupported probability or numerical range")]
    Mass,
    /// Liveness was withdrawn before completion.
    #[error("trajectory computation cancelled")]
    Cancelled,
    /// The bounded wire format rejected the value.
    #[error("invalid or excessive research payload")]
    Wire,
}

fn check(live: &mut impl FnMut() -> bool) -> Result<(), ModelError> {
    live().then_some(()).ok_or(ModelError::Cancelled)
}

/// Typed data and finite support for a single authorized observation design.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Projection {
    /// Contiguous zero-based class identifiers, one per trajectory.
    pub classes: Vec<usize>,
    /// Canonical trajectories in the same order for every scenario.
    pub states: Vec<channels::Trajectory>,
    /// Mutually exclusive alternatives for the same scientific model.
    pub scenarios: Vec<Regime>,
    /// Ordered, already authorized observations.
    pub observations: channels::Observations,
}

/// Parameters fixed jointly for the complete roster in one alternative.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Regime {
    /// Prior scenario probability.
    pub weight: f64,
    /// Base trajectory probabilities conditional on this scenario.
    pub prior: Vec<f64>,
    /// Shared source, document and observation mechanism.
    pub channel_scenario: channels::Scenario,
}

impl Projection {
    /// Compile typed inputs without a cancellation hook.
    pub fn compile(&self) -> Result<Law, ModelError> {
        self.compile_checked(|| true)
    }

    /// Check bounds before compiling any scenario and poll through emission.
    pub fn compile_checked(
        &self,
        mut live: impl FnMut() -> bool,
    ) -> Result<Law, ModelError> {
        check(&mut live)?;
        if self.states.len() != self.classes.len() {
            return Err(ModelError::Design);
        }
        validate_shape(
            &self.classes,
            self.observations.rows.len(),
            self.scenarios.len(),
        )?;
        validate_prior(
            &self.classes,
            self.scenarios
                .iter()
                .map(|r| (r.weight, r.prior.as_slice())),
        )?;
        let mut compiled = Vec::with_capacity(self.scenarios.len());
        for regime in &self.scenarios {
            check(&mut live)?;
            let result = self.observations.compile_checked(
                &self.states,
                &regime.channel_scenario,
                &mut live,
            );
            check(&mut live)?;
            compiled.push(Scenario {
                weight: regime.weight,
                prior: regime.prior.clone(),
                log_mass: result.map_err(|_| ModelError::Design)?,
            });
        }
        let law = Law::new(self.classes.clone(), compiled)?;
        check(&mut live)?;
        Ok(law)
    }
}

/// A supplied emission table has unverified normalization and provenance.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    /// Positive mass of this global scenario.
    pub weight: f64,
    /// Positive mass per trajectory, summing to one.
    pub prior: Vec<f64>,
    /// Absolute natural log masses indexed first by row, then trajectory.
    pub log_mass: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
struct Component {
    log_weight: f64,
    log_prior: Vec<f64>,
    rows: Vec<Vec<f64>>,
}

/// Validated dimensions, priors and absolute log masses.
#[derive(Clone, Debug)]
pub struct Law {
    classes: Vec<usize>,
    count: usize,
    components: Vec<Component>,
    offsets: Vec<f64>,
    total_offset: f64,
}

fn validate_shape(
    classes: &[usize],
    n: usize,
    t: usize,
) -> Result<usize, ModelError> {
    if !(1..=MAX_ROWS).contains(&n) ||
        !(1..=MAX_SCENARIOS).contains(&t) ||
        !(1..=MAX_STATES).contains(&classes.len())
    {
        return Err(ModelError::Design);
    }
    let largest = classes.iter().copied().max().ok_or(ModelError::Design)?;
    if largest >= classes.len() || (0..=largest).any(|k| !classes.contains(&k))
    {
        return Err(ModelError::Design);
    }
    Ok(largest + 1)
}

fn simplex(values: &[f64]) -> Result<(), ModelError> {
    if values.iter().all(|&x| x > 0. && x <= 1.) &&
        (values.iter().sum::<f64>() - 1.).abs() <= 1e-12
    {
        Ok(())
    } else {
        Err(ModelError::Mass)
    }
}

fn validate_prior<'a>(
    classes: &[usize],
    entries: impl Iterator<Item = (f64, &'a [f64])>,
) -> Result<(), ModelError> {
    let mut weights = Vec::new();
    for (weight, prior) in entries {
        if prior.len() != classes.len() {
            return Err(ModelError::Design);
        }
        simplex(prior)?;
        weights.push(weight);
    }
    simplex(&weights)
}

impl Law {
    /// Admit unverified research matrices. This constructor never
    /// authenticates observations or validates the normalization of a
    /// channel over outcomes.
    pub fn new(
        classes: Vec<usize>,
        scenarios: Vec<Scenario>,
    ) -> Result<Self, ModelError> {
        let n = scenarios.first().ok_or(ModelError::Design)?.log_mass.len();
        let count = validate_shape(&classes, n, scenarios.len())?;
        validate_prior(
            &classes,
            scenarios.iter().map(|r| (r.weight, r.prior.as_slice())),
        )?;
        let mut offsets = vec![f64::NEG_INFINITY; n];
        let mut components = Vec::with_capacity(scenarios.len());
        for s in scenarios {
            if s.log_mass.len() != n {
                return Err(ModelError::Design);
            }
            for (row, offset) in s.log_mass.iter().zip(&mut offsets) {
                if row.len() != classes.len() {
                    return Err(ModelError::Design);
                }
                for &x in row {
                    if !(-1e9..=0.).contains(&x) {
                        return Err(ModelError::Mass);
                    }
                    *offset = offset.max(x);
                }
            }
            components.push(Component {
                log_weight: s.weight.ln(),
                log_prior: s.prior.into_iter().map(f64::ln).collect(),
                rows: s.log_mass,
            });
        }
        let total_offset = score::sum(offsets.iter().copied());
        Ok(Self {
            classes,
            count,
            components,
            offsets,
            total_offset,
        })
    }

    /// Replace the shared scenario prior while retaining the compiled
    /// observations and trajectory laws. Weights follow the original order.
    ///
    /// # Errors
    /// Reject a different support size or a nonpositive, nonfinite or
    /// unnormalized distribution.
    pub fn with_scenario_weights(
        mut self,
        weights: &[f64],
    ) -> Result<Self, ModelError> {
        if self.components.len() != weights.len() {
            return Err(ModelError::Design);
        }
        simplex(weights)?;
        for (scenario, weight) in self.components.iter_mut().zip(weights) {
            scenario.log_weight = weight.ln();
        }
        Ok(self)
    }

    /// Roster size.
    pub fn size(&self) -> usize {
        self.offsets.len()
    }

    /// Number of supported trajectories.
    pub fn states(&self) -> usize {
        self.classes.len()
    }

    /// Number of global alternatives.
    pub fn scenarios(&self) -> usize {
        self.components.len()
    }

    /// Number of populated classes.
    pub fn classes(&self) -> usize {
        self.count
    }

    /// Class assignment of the supplied trajectory.
    pub fn class(&self, h: usize) -> Option<usize> {
        self.classes.get(h).copied()
    }

    /// Global scenario log weight.
    pub fn log_scenario(&self, t: usize) -> Option<f64> {
        Some(self.components.get(t)?.log_weight)
    }

    /// Trajectory log probabilities for a fixed global scenario.
    pub fn log_prior(&self, t: usize) -> Option<&[f64]> {
        Some(&self.components.get(t)?.log_prior)
    }

    /// Absolute emission log masses for an observation.
    pub fn row(&self, t: usize, i: usize) -> Option<&[f64]> {
        Some(self.components.get(t)?.rows.get(i)?)
    }

    /// Common row maximum over every trajectory and scenario.
    pub fn offset(&self, i: usize) -> Option<f64> {
        self.offsets.get(i).copied()
    }

    /// Restore this additive constant exactly once for absolute log evidence.
    pub fn total_offset(&self) -> f64 {
        self.total_offset
    }
}
