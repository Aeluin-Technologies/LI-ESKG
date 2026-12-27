//! Exact, advisory collective decisions with explicit abstention.
//! No host identity or authority can be inferred from this result.

use std::collections::{BTreeMap, BTreeSet};

use super::{Report, SolveError, Status};

/// All costs lie in [0,1]. Restrict actions to feasible worlds.
#[derive(Clone, Copy)]
pub enum Loss {
    /// Whole-partition zero-one loss.
    Map,
    /// Expected fraction of pair mistakes, equal merge and split costs.
    Binder,
    /// False merge costs this many false splits, normalized by merge cost.
    /// A zero ratio is invalid.
    AsymmetricBinder {
        /// Cost of one false merge relative to one false split.
        merge_cost: u32,
    },
    /// Expected variation of information divided by log(n).
    Variation,
    /// Posterior signed disagreement, affinely equivalent to Binder.
    Correlation,
}

/// Indices refer to the unchanged exact report. The absence of direct
/// support is independent of agreement between optimal actions.
pub struct Review {
    /// Unique minimizer only when its risk is strictly below abstention.
    pub recommendation: Option<usize>,
    /// All optima within numerical tolerance.
    pub minima: Vec<usize>,
    /// Minimum expected normalized loss.
    pub risk: f64,
    /// Co-assigned under every minimum.
    pub forced: Vec<(usize, usize)>,
    /// Co-assigned under some but not all minima.
    pub optional: Vec<(usize, usize)>,
    /// Co-assigned in at least one minimum without direct positive support.
    pub unsupported: Vec<(usize, usize)>,
}

fn information(a: &[usize], b: &[usize]) -> f64 {
    let n = a.len() as f64;
    let mut left = BTreeMap::new();
    let mut right = BTreeMap::new();
    let mut joint = BTreeMap::new();
    for (&x, &y) in a.iter().zip(b) {
        *left.entry(x).or_insert(0_u32) += 1;
        *right.entry(y).or_insert(0_u32) += 1;
        *joint.entry((x, y)).or_insert(0_u32) += 1;
    }
    let mass = |v: &u32| f64::from(*v) * f64::from(*v).ln();
    let parts = left.values().chain(right.values()).map(mass).sum::<f64>();
    (parts - 2.0 * joint.values().map(mass).sum::<f64>()) / (n * n.ln())
}

/// Compare all feasible actions for a previously verified exact report.
/// Caller supplies the cost of deferring, and pairs with positive direct
/// evidence. The result is a review aid and cannot authorize publication.
///
/// # Errors
/// Returns an error on unsupported size, missing support, malformed
/// probability mass or a non-exact report. At most 203 worlds on 2–6
/// occurrences are eligible. Preserve abstention on refusal.
pub fn review(
    report: &Report,
    loss: Loss,
    defer: f64,
    positive: &[(usize, usize)],
) -> Result<Review, SolveError> {
    let worlds = &report.partitions;
    let n = worlds.first().ok_or(SolveError::Invalid)?.labels.len();
    if !(2..=6).contains(&n) || worlds.len() > 203 || positive.len() > 15 {
        return Err(SolveError::Budget);
    }
    let count = n * (n - 1) / 2;
    if matches!(loss, Loss::AsymmetricBinder { merge_cost: 0 }) ||
        report.status != Status::Exact ||
        report.omitted_mass_bound != 0.0 ||
        !(0.0..=1.0).contains(&defer) ||
        positive.iter().any(|&(i, j)| i >= j || j >= n) ||
        worlds.iter().any(|p| {
            p.labels.len() != n ||
                !(0.0 < p.probability && p.probability <= 1.0)
        }) ||
        (worlds.iter().map(|p| p.probability).sum::<f64>() - 1.0).abs() >
            1e-12
    {
        return Err(SolveError::Invalid);
    }
    let edges: Vec<_> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .collect();
    let mask = |labels: &[usize]| {
        edges
            .iter()
            .map(|&(i, j)| labels.get(i) == labels.get(j))
            .collect::<Vec<_>>()
    };
    let masks: Vec<_> = worlds.iter().map(|p| mask(&p.labels)).collect();
    if masks.iter().collect::<BTreeSet<_>>().len() != worlds.len() {
        return Err(SolveError::Invalid);
    }
    let mut probabilities = vec![0.0; count];
    for (row, w) in masks.iter().zip(worlds) {
        for (sum, &same) in probabilities.iter_mut().zip(row) {
            if same {
                *sum += w.probability;
            }
        }
    }
    let mut costs = Vec::new();
    for (prediction, w) in masks.iter().zip(worlds) {
        let cost = match loss {
            Loss::Map => 1.0 - w.probability,
            Loss::Variation => worlds
                .iter()
                .map(|v| v.probability * information(&w.labels, &v.labels))
                .sum(),
            Loss::AsymmetricBinder { merge_cost } => {
                prediction
                    .iter()
                    .zip(&probabilities)
                    .map(|(&same, &p)| {
                        if same {
                            1. - p
                        } else {
                            p / f64::from(merge_cost)
                        }
                    })
                    .sum::<f64>() /
                    count as f64
            },
            Loss::Binder | Loss::Correlation => {
                prediction
                    .iter()
                    .zip(&probabilities)
                    .map(|(&same, &p)| {
                        if matches!(loss, Loss::Binder) {
                            if same { 1.0 - p } else { p }
                        } else {
                            p.min(1.0 - p) +
                                if same != (p > 0.5) {
                                    (2.0 * p - 1.0).abs()
                                } else {
                                    0.0
                                }
                        }
                    })
                    .sum::<f64>() /
                    count as f64
            },
        };
        costs.push(cost.clamp(0.0, 1.0));
    }
    let risk = costs.iter().copied().fold(f64::INFINITY, f64::min);
    let minima: Vec<_> = costs
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (r <= risk + 1e-12).then_some(i))
        .collect();
    let recommendation = match minima.as_slice() {
        [i] if risk + 1e-12 < defer => Some(*i),
        _ => None,
    };
    let mut forced = Vec::new();
    let mut optional = Vec::new();
    let mut unsupported = Vec::new();
    for (k, &pair) in edges.iter().enumerate() {
        let hits = minima
            .iter()
            .filter(|&&i| masks.get(i).and_then(|v| v.get(k)) == Some(&true))
            .count();
        if hits > 0 {
            if hits == minima.len() {
                forced.push(pair);
            } else {
                optional.push(pair);
            }
            if !positive.contains(&pair) {
                unsupported.push(pair);
            }
        }
    }
    Ok(Review {
        risk,
        minima,
        recommendation,
        forced,
        optional,
        unsupported,
    })
}
