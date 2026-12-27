//! Finite histories of simultaneous truths and checked set reports.
//!
//! The caller owns authorization, version selection and the one-to-one
//! mapping from effective report revisions to these rows. Use the bounded
//! dependence wire reader for external inputs. Compilation validates the
//! design and computes absolute log masses, without publishing identities.

pub mod calibration;
mod compile;
#[cfg(test)]
mod tests;
mod validate;

use serde::{Deserialize, Serialize};

/// Pinned revision of the reporting law.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum VersionId {
    /// Set-valued truth, Bernoulli reporting and row-level shocks.
    #[serde(rename = "set_trajectory_v1")]
    SetTrajectoryV1,
}

/// Complete authorized observation design for one knowledge cut.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Projection {
    /// Scientific law version, independent of transaction numbering.
    pub version: VersionId,
    /// Latest recording time included in this authorized snapshot.
    pub known_at: i64,
    /// Cardinality of each field's declared option vocabulary.
    pub domains: Vec<usize>,
    /// Contiguous zero-based class per trajectory for partial collapse.
    pub classes: Vec<usize>,
    /// Distinct plausible histories, never unioned across alternatives.
    pub states: Vec<Trajectory>,
    /// Joint scenarios drawn once for the population.
    pub scenarios: Vec<Regime>,
    /// Effective reports in pinned occurrence order.
    pub rows: Vec<Row>,
}

/// One possible history. Separate entities can share this same history.
#[derive(
    Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize,
)]
#[serde(deny_unknown_fields)]
pub struct Trajectory {
    /// Valid-time versions in strictly increasing order.
    pub versions: Vec<Version>,
}

impl Trajectory {
    /// Lookup on a validated trajectory. Return None before the first
    /// start. Each version ends just before the next start.
    pub fn at(&self, valid_at: i64) -> Option<&Version> {
        let index = self.versions.partition_point(|v| v.since <= valid_at);
        self.versions.get(index.checked_sub(1)?)
    }
}

/// A simultaneous collection of nonempty truth sets.
#[derive(
    Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize,
)]
#[serde(deny_unknown_fields)]
pub struct Version {
    /// Inclusive start in valid time.
    pub since: i64,
    /// One strictly increasing list of member indices per field.
    pub values: Vec<Vec<usize>>,
}

/// The effective revision of one occurrence.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    /// Local instrument index shared across scenarios.
    pub source: usize,
    /// Time queried on the entity trajectory.
    pub valid_at: i64,
    /// Time selecting the reporting instrument epoch.
    pub observed_at: i64,
    /// Transaction timestamp of this report revision.
    pub recorded_at: i64,
    /// Exogenous, fully observed covariate for conditional reporting.
    pub context: bool,
    /// Missing fields are None. A checked empty subset is Some(vec![]).
    pub reports: Vec<Option<Vec<usize>>>,
}

/// Joint hypotheses on population and instrument parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Regime {
    /// Positive mass among the global alternatives.
    pub weight: f64,
    /// Normalized positive base mass in trajectory order.
    pub prior: Vec<f64>,
    /// Sparse potentials over this same finite support.
    pub features: Vec<Feature>,
    /// Ordered instrument epochs per source.
    pub sources: Vec<Vec<Epoch>>,
}

/// One instrument interval. The shock selects a profile once per row.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Epoch {
    /// Inclusive start in observation time.
    pub since: i64,
    /// Probability of selecting the degraded profile.
    pub shock: f64,
    /// Unshocked stages in field order.
    pub clean: Vec<Channel>,
    /// Jointly degraded stages in field order.
    pub degraded: Vec<Channel>,
}

/// Stage probabilities conditional on source, epoch and realized shock.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Channel {
    /// Detection probability among true options.
    pub sensitivity: f64,
    /// Rejection probability among false options.
    pub specificity: f64,
    /// Omission probability among detected members.
    pub omission: f64,
    /// Introduction probability among correctly rejected nonmembers.
    pub introduction: f64,
    /// Selection of missing versus checked, before option reporting.
    pub missing: Missing,
}

/// Absence of the entire field, conditional on the instrument profile.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Missing {
    /// Conditionally constant given the instrument and row regime.
    Mcar {
        /// Probability of absence.
        rate: f64,
    },
    /// Context-specific rates, given an observed exogenous covariate.
    Mar {
        /// Rates at context false and true, in that order.
        rates: [f64; 2],
    },
    /// Selection on unobserved truth cardinality.
    Mnar {
        /// Rates at singleton and multiple membership, respectively.
        rates: [f64; 2],
    },
}

/// Unary or pairwise potential on simultaneous memberships.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    /// Valid instant queried on every supported trajectory.
    pub at: i64,
    /// Required membership.
    pub left: Atom,
    /// Optional second membership, in a different field.
    pub right: Option<Atom>,
    /// Log tilt when all required memberships hold.
    pub log_weight: f64,
}

/// Membership of one vocabulary option in a particular field.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Atom {
    /// Field ordinal.
    pub field: usize,
    /// Zero-based index in this field's vocabulary.
    pub value: usize,
}
