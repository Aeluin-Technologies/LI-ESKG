//! Partial pooling for independent, directly audited reporting stages.
//!
//! The caller supplies one predeclared group of comparable strata at a
//! time. Counts must come from separate, verified observations with known
//! truth and shock state. The API never converts checked reports to audits.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::dependence::ModelError;

/// A stratum within one predeclared comparability group.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stratum {
    /// Local instrument.
    pub source: usize,
    /// Local field.
    pub field: usize,
    /// Observation-time instrument version.
    pub epoch: usize,
    /// Independently observed quality state.
    pub degraded: bool,
    /// Type of independent validation available.
    pub evidence: Evidence,
}

/// What an external verification process actually observed.
#[derive(Clone, Copy, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Evidence {
    /// Final reports only. Stage rates cannot be disentangled.
    ReportsOnly,
    /// Intermediate outcomes from a common verified cohort.
    Audited {
        /// True membership opportunities.
        members: u32,
        /// Members initially detected.
        detected: u32,
        /// Detected members omitted during transfer.
        omitted: u32,
        /// True nonmembership opportunities.
        nonmembers: u32,
        /// Nonmembers correctly rejected initially.
        rejected: u32,
        /// Rejected nonmembers later added in error.
        introduced: u32,
    },
}

/// Conditional beta parameters. Both shapes are integers in 1..=4096.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Beta {
    /// Success shape.
    pub alpha: u32,
    /// Failure shape.
    pub beta: u32,
}

/// One shared population hypothesis, integrated once across all strata.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hyperstate {
    /// Positive prior mass, normalized across the hypotheses.
    pub weight: f64,
    /// Sensitivity, specificity, omission and introduction, in that order.
    pub stages: [Beta; 4],
}

/// No estimates are returned for unverified stages or absent trials.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Rate {
    /// Unknown intermediate outcomes.
    Unidentified,
    /// No eligible opportunity in this stratum.
    NoTrials,
    /// Conditional on the audit design and the hierarchical prior.
    Audited {
        /// Direct trial count.
        trials: u32,
        /// Posterior mean including borrowing across strata.
        mean: f64,
        /// Posterior variance including hyperstate uncertainty.
        variance: f64,
    },
}

/// Uncertainty in population effects and individual stratum rates.
#[derive(Serialize)]
pub struct Calibration {
    /// Posterior masses in supplied hyperstate order.
    pub weights: Vec<f64>,
    /// Rates in input stratum and stage order.
    pub strata: Vec<[Rate; 4]>,
}

type Counts = [(u32, u32); 4];
type Checked<T> = Result<T, ModelError>;

impl Evidence {
    fn trials(self) -> Checked<Option<Counts>> {
        let Self::Audited {
            members,
            detected,
            omitted,
            nonmembers,
            rejected,
            introduced,
        } = self
        else {
            return Ok(None);
        };
        if detected > members ||
            omitted > detected ||
            rejected > nonmembers ||
            introduced > rejected
        {
            return Err(ModelError::Design);
        }
        Ok(Some([
            (detected, members),
            (rejected, nonmembers),
            (omitted, detected),
            (introduced, rejected),
        ]))
    }
}

fn update(
    weights: &[f64],
    prior: &[Hyperstate],
    counts: Option<Counts>,
) -> [Rate; 4] {
    let Some(table) = counts else {
        return [Rate::Unidentified; 4];
    };
    std::array::from_fn(|j| {
        let (y, n) = table[j];
        if n == 0 {
            return Rate::NoTrials;
        }
        let conditional = prior.iter().zip(weights).map(|(h, &w)| {
            let shape = h.stages[j];
            let a = f64::from(shape.alpha + y);
            let b = f64::from(shape.beta + n - y);
            let m = a / (a + b);
            (w, m, m * (1. - m) / (a + b + 1.))
        });
        let mean = conditional.clone().map(|(w, m, _)| w * m).sum::<f64>();
        let variance = conditional
            .map(|(w, m, v)| w * (v + (m - mean).powi(2)))
            .sum::<f64>();
        Rate::Audited {
            trials: n,
            mean,
            variance,
        }
    })
}

/// Fit independent beta stages conditional on one shared hyperstate.
/// Common binomial coefficients cancel from the normalized weights.
///
/// # Errors
/// Rejects duplicate strata, invalid stages, absent priors, unsupported
/// numerical ranges, cancellation or over a million total stage trials.
pub fn calibrate(
    prior: &[Hyperstate],
    group: &[Stratum],
    mut live: impl FnMut() -> bool,
) -> Checked<Calibration> {
    if !(1..=4).contains(&prior.len()) ||
        !(1..=256).contains(&group.len()) ||
        prior.iter().any(|h| {
            !(h.weight > 0. && h.weight <= 1.) ||
                h.stages.iter().any(|b| {
                    !(1..=4096).contains(&b.alpha) ||
                        !(1..=4096).contains(&b.beta)
                })
        }) ||
        (prior.iter().map(|h| h.weight).sum::<f64>() - 1.).abs() > 1e-12
    {
        return Err(ModelError::Design);
    }
    let mut keys = BTreeSet::new();
    let mut total = 0u64;
    let mut tables = Vec::with_capacity(group.len());
    for x in group {
        if x.source >= 16 ||
            x.field >= 16 ||
            x.epoch >= 64 ||
            !keys.insert((x.source, x.field, x.epoch, x.degraded))
        {
            return Err(ModelError::Design);
        }
        let counts = x.evidence.trials()?;
        if let Some(table) = counts {
            total += table.iter().map(|&(_, n)| u64::from(n)).sum::<u64>();
        }
        tables.push(counts);
    }
    if total > 1_000_000 {
        return Err(ModelError::Design);
    }
    let mut weights = Vec::with_capacity(prior.len());
    for h in prior {
        let mut log = h.weight.ln();
        let mut carry = 0.;
        for table in tables.iter().flatten() {
            for (&(y, n), b) in table.iter().zip(h.stages) {
                for i in 0..n {
                    if i.is_multiple_of(256) && !live() {
                        return Err(ModelError::Cancelled);
                    }
                    let next =
                        if i < y { b.alpha + i } else { b.beta + (i - y) };
                    let value = (f64::from(next) /
                        f64::from(b.alpha + b.beta + i))
                    .ln() -
                        carry;
                    let sum = log + value;
                    carry = (sum - log) - value;
                    log = sum;
                }
            }
        }
        weights.push(log);
    }
    let peak = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for v in &mut weights {
        *v = (*v - peak).exp();
    }
    let z = weights.iter().sum::<f64>();
    for v in &mut weights {
        *v /= z;
        if !v.is_normal() {
            return Err(ModelError::Mass);
        }
    }
    let strata = tables
        .into_iter()
        .map(|c| update(&weights, prior, c))
        .collect();
    if !live() {
        return Err(ModelError::Cancelled);
    }
    Ok(Calibration { weights, strata })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separates_identification_from_hierarchical_borrowing() -> Checked<()> {
        let prior = [
            Hyperstate {
                weight: 0.5,
                stages: [Beta { alpha: 1, beta: 1 }; 4],
            },
            Hyperstate {
                weight: 0.5,
                stages: [Beta { alpha: 3, beta: 1 }; 4],
            },
        ];
        let first = Stratum {
            source: 0,
            field: 0,
            epoch: 0,
            degraded: false,
            evidence: Evidence::Audited {
                members: 1,
                detected: 1,
                omitted: 1,
                nonmembers: 0,
                rejected: 0,
                introduced: 0,
            },
        };
        let other = Stratum {
            source: 1,
            evidence: Evidence::ReportsOnly,
            ..first
        };
        let result = calibrate(&prior, &[first, other], || true)?;
        let [w, _] = result.weights.as_slice() else {
            return Err(ModelError::Design);
        };
        assert!((*w - 4. / 13.).abs() < 1e-12);
        let [verified, unknown] = result.strata.as_slice() else {
            return Err(ModelError::Design);
        };
        assert_eq!(*unknown, [Rate::Unidentified; 4]);
        let [
            Rate::Audited { mean, variance, .. },
            Rate::NoTrials,
            _,
            Rate::NoTrials,
        ] = verified
        else {
            return Err(ModelError::Design);
        };
        assert!((*mean - (4. * 2. / 3. + 9. * 4. / 5.) / 13.).abs() < 1e-12);
        assert!(*variance > 0.);
        let second = Stratum { source: 1, ..first };
        let both = calibrate(&prior, &[first, second], || true)?;
        assert!(both.weights.first() < result.weights.first());
        assert!(calibrate(&prior, &[first, first], || true).is_err());
        assert!(calibrate(&prior, &[first], || false).is_err());
        let invalid = Stratum {
            evidence: Evidence::Audited {
                members: 1,
                detected: 0,
                omitted: 1,
                nonmembers: 1,
                rejected: 1,
                introduced: 0,
            },
            ..first
        };
        assert!(calibrate(&prior, &[invalid], || true).is_err());
        Ok(())
    }
}
