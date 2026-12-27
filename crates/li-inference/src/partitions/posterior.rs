//! Normalize once over retained worlds, then project joint events.

use super::model::Layer;
use super::search::{Budget, Prefix};
use super::{Partition, Report, SolveError, Status, live};
use crate::finite::mass::Mass;

/// Disjoint prefixes discarded at a single depth, before future factors.
pub(super) struct Discarded {
    depth: usize,
    count: u32,
    peak: f64,
}

impl Discarded {
    pub fn new(depth: usize) -> Self {
        Self {
            depth,
            count: 0,
            peak: f64::NEG_INFINITY,
        }
    }

    pub fn include(&mut self, score: f64) {
        // At most 65,536 retained parents and 256 children per parent.
        self.count += 1;
        self.peak = self.peak.max(score);
    }

    pub fn nonempty(&self) -> bool {
        self.count > 0
    }

    fn ratio(&self, layers: &[Layer<'_>], peak: f64) -> f64 {
        let mut upper = self.peak;
        let mut bits = self.count.next_power_of_two().ilog2();
        for (index, layer) in layers.iter().enumerate().skip(self.depth) {
            // At depth i at most i+1 choices remain. Adding all positive
            // terms in score order upper-bounds even rounded finite scores.
            upper += layer.ceiling;
            bits += (index + 1).next_power_of_two().ilog2();
        }
        if !upper.is_finite() {
            return 1.0;
        }
        // exp(-d) <= 2^(-d) for d >= 0. Use a dyadic upper bound
        // relative to the single heaviest retained world. Avoid exp
        // underflow and never round an omitted contribution to zero.
        let gap = (peak - upper).next_down();
        let mut exponent = f64::from(bits);
        let mut ratio = 1.0;
        while exponent + 1.0 <= gap && ratio > f64::MIN_POSITIVE {
            ratio *= 0.5;
            exponent += 1.0;
        }
        ratio
    }
}

fn qualify(
    layers: &[Layer<'_>],
    discarded: &[Discarded],
    peak: f64,
    tolerance: f64,
) -> (Status, f64) {
    if discarded.is_empty() {
        return (Status::Exact, 0.0);
    }
    let mut bound = 0.0;
    for group in discarded {
        bound = (bound + group.ratio(layers, peak)).next_up().min(1.0);
    }
    let status = if bound <= tolerance {
        Status::ApproximateConverged
    } else {
        Status::ApproximateUnconverged
    };
    (status, bound)
}

fn marginalize(
    size: usize,
    partitions: &[Partition],
    check: &impl Fn() -> bool,
) -> Result<Vec<(usize, usize, f64)>, SolveError> {
    let mut marginals = Vec::new();
    marginals
        .try_reserve_exact(size * (size - 1) / 2)
        .map_err(|_| SolveError::Budget)?;
    for i in 0..size {
        for j in i + 1..size {
            live(check)?;
            let mut same = Mass::default();
            for row in partitions {
                if row.labels.get(i) == row.labels.get(j) {
                    same.add(row.probability);
                }
            }
            marginals.push((i, j, same.probability()?));
        }
    }
    Ok(marginals)
}

pub(super) fn normalize(
    layers: &[Layer<'_>],
    mut frontier: Vec<Prefix>,
    discarded: Vec<Discarded>,
    budget: &mut Budget,
    check: &impl Fn() -> bool,
) -> Result<Report, SolveError> {
    let n = layers.len();
    let units = (1 + n * (n - 1) / 2)
        .checked_mul(frontier.len())
        .ok_or(SolveError::Budget)?;
    if !budget.charge(units) {
        return Ok(budget.empty(Status::Truncated));
    }
    let peak = frontier
        .iter()
        .map(|p| p.score)
        .reduce(f64::max)
        .ok_or(SolveError::Infeasible)?;
    let (status, omitted_mass_bound) =
        qualify(layers, &discarded, peak, budget.tolerance);
    let mut sum = Mass::default();
    for prefix in &mut frontier {
        live(check)?;
        prefix.score = (prefix.score - peak).exp();
        sum.add(prefix.score);
    }
    let mut partitions = Vec::new();
    partitions
        .try_reserve_exact(frontier.len())
        .map_err(|_| SolveError::Budget)?;
    let mut total = Mass::default();
    for prefix in frontier {
        let probability = prefix.score / sum.total();
        if !probability.is_finite() || probability <= 0.0 {
            return Err(SolveError::Numeric);
        }
        total.add(probability);
        partitions.push(Partition {
            labels: prefix.labels,
            probability,
        });
    }
    if (total.total() - 1.0).abs() > 1e-10 {
        return Err(SolveError::Numeric);
    }
    partitions.sort_unstable_by(|a, b| {
        b.probability
            .total_cmp(&a.probability)
            .then_with(|| a.labels.cmp(&b.labels))
    });
    let marginals = marginalize(n, &partitions, check)?;
    Ok(Report {
        status,
        partitions,
        marginals,
        omitted_mass_bound,
        work: budget.spent,
    })
}
