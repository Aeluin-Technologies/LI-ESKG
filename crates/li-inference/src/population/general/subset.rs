//! Exact private posterior summaries and Bayes risks on a complete roster.
//! The solver never materializes a world or chooses an identity. See
//! docs/general/SubsetProtocol.md for the factorization and numerical domain.

pub mod condition;
pub mod empirical;
mod mass;
mod risk;

use li_core::dependence::{ModelError, Projection};
use li_core::population::PopulationPin;

use super::{
    Fallible, Invalid, Law, Numeric, Rates, Selection, SolveError, at, at_mut,
    check,
};

const MAX: usize = 12;

/// One preauthorized complete population. The caller must fence all use
/// and establish that no potentially matching records were cut away.
pub struct Problem<'a> {
    /// Typed data and prespecified states and observation scenarios.
    pub projection: &'a Projection,
    /// Explicit registry selection evaluated at the full size.
    pub selection: Selection,
    /// Canonical candidate partitions scored in supplied order.
    pub actions: &'a [Vec<usize>],
    /// False merge penalty for weighted Binder.
    pub merge_cost: f64,
    /// False split penalty for weighted Binder.
    pub split_cost: f64,
    /// Solver work ceiling, excluding separately bounded compilation.
    pub work: u64,
    /// Solver byte ceiling, excluding the bounded compiler and codec.
    pub bytes: u64,
}

/// Confidential research statistics without any authority to publish.
/// Each loss triple is symmetric Binder, weighted Binder and normalized VI.
#[derive(Debug, PartialEq)]
pub struct Reference {
    /// Absolute observation log probability, integrating the prior.
    pub log_evidence: f64,
    /// Posterior mass on one through n blocks.
    pub counts: Vec<f64>,
    /// Posterior weights of the common scenarios in input order.
    pub scenarios: Vec<f64>,
    /// Co-reference masses in lexicographic upper-triangle order.
    pub probabilities: Vec<f64>,
    /// Independently summed separation masses in the same order.
    pub complements: Vec<f64>,
    /// Global Bayes risks over all partitions.
    pub minimum: [f64; 3],
    /// Next distinct partition risks, including ties at the minima.
    pub runner_up: [f64; 3],
    /// Posterior expected losses on the supplied partitions.
    pub risks: Vec<[f64; 3]>,
    /// Deterministic work reservation.
    pub work: u64,
    /// Deterministic payload reservation, separate from process RSS.
    pub bytes: u64,
}

#[derive(Clone, Copy, Default)]
struct Sum {
    total: f64,
    carry: f64,
}

impl Sum {
    fn add(&mut self, value: f64) {
        let y = value - self.carry;
        let next = self.total + y;
        self.carry = (next - self.total) - y;
        self.total = next;
    }
}

fn positive(x: f64) -> Fallible<f64> {
    (x > 0. && x.is_normal()).then_some(x).ok_or(Numeric)
}

fn agree(x: f64, y: f64) -> Fallible<()> {
    ((x - y).abs() < 1e-10).then_some(()).ok_or(Numeric)
}

// Every child excludes the least bit of mask. The remaining rows form
// the unique anchored block, even when the child is empty.
fn splits(mask: usize) -> impl Iterator<Item = (usize, usize)> {
    let free = mask & (mask - 1);
    std::iter::successors(Some(free), move |s| {
        s.checked_sub(1).map(|p| p & free)
    })
    .map(move |child| (mask ^ child, child))
}

fn canonical(labels: &[usize], rows: usize) -> Fallible<()> {
    if labels.len() != rows {
        return Err(Invalid);
    }
    let mut next = 0;
    for &id in labels {
        if id > next {
            return Err(Invalid);
        }
        next += usize::from(id == next);
    }
    Ok(())
}

fn reserve(p: &Problem<'_>) -> Fallible<(u64, u64)> {
    let rows = p.projection.observations.rows.len();
    let states = p.projection.states.len();
    let scenarios = p.projection.scenarios.len();
    if !(2..=MAX).contains(&rows) ||
        !(1..=64).contains(&states) ||
        p.projection.classes.len() != states ||
        !(1..=4).contains(&scenarios) ||
        p.actions.len() > 512 ||
        ![p.merge_cost, p.split_cost]
            .iter()
            .all(|v| (0.001..=1000.).contains(v))
    {
        return Err(Invalid);
    }
    PopulationPin::new(p.selection, rows).map_err(|_| Invalid)?;
    for labels in p.actions {
        canonical(labels, rows)?;
    }
    // All products bounded by n<=12, t<=4, h<=64 and j<=512 above.
    let n = rows as u64;
    let m = 1_u64 << n;
    let t = scenarios as u64;
    let h = states as u64;
    let j = p.actions.len() as u64;
    let work = [
        128 * m * m,
        64 * (t + 4) * (n + 1) * 3u64.pow(rows as u32),
        128 * m * (t + 1) * (n + 1) * (h + n + 1),
        128 * n * (j + 1),
        65536,
    ]
    .into_iter()
    .try_fold(0u64, u64::checked_add)
    .ok_or(SolveError::Budget)?;
    let bytes = [
        1024 * m,
        64 * m * (n + 1),
        512 * (j + 1),
        64 * n * h * t,
        262144,
    ]
    .into_iter()
    .try_fold(0u64, u64::checked_add)
    .ok_or(SolveError::Budget)?;
    if !(work..=1_000_000_000_000).contains(&p.work) ||
        !(bytes..=536_870_912).contains(&p.bytes)
    {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes))
}

// Include repeated joins at the same size, a trajectory prior per row
// and one common scenario. Bell(12) < exp(16). See the X1 envelope.
fn envelope(law: &Law, rates: &Rates) -> Fallible<()> {
    let mut row_width = [0_f64; MAX];
    let (mut prior, mut weight) = (0_f64, 0_f64);
    for t in 0..law.scenarios() {
        weight = weight.max(-law.log_scenario(t).ok_or(Invalid)?);
        for &v in law.log_prior(t).ok_or(Invalid)? {
            prior = prior.max(-v);
        }
        for (i, width) in row_width.iter_mut().take(law.size()).enumerate() {
            let offset = law.offset(i).ok_or(Invalid)?;
            for &v in law.row(t, i).ok_or(Invalid)? {
                *width = width.max(offset - v);
            }
        }
    }
    let rate = rates
        .birth
        .iter()
        .chain(&rates.join)
        .map(|x| x.abs())
        .fold(0., f64::max);
    let limit = (rate + prior) * law.size() as f64 +
        weight +
        row_width.iter().sum::<f64>();
    (limit <= 280.).then_some(()).ok_or(Numeric)
}

/// Compute posterior summaries and both global and supplied action risks.
///
/// # Errors
/// Return no partial output on invalid design, unacceptable bounds,
/// cancellation, lost probability mass or a failed normalization check.
pub fn reference(
    problem: &Problem<'_>,
    live: impl Fn() -> bool,
) -> Fallible<Reference> {
    check(&live)?;
    let (work, bytes) = reserve(problem)?;
    check(&live)?;
    let law =
        problem
            .projection
            .compile_checked(&live)
            .map_err(|e| match e {
                ModelError::Cancelled => SolveError::Cancelled,
                ModelError::Mass => Numeric,
                _ => Invalid,
            })?;
    let rates = Rates::new(problem.selection.prior, law.size())?;
    envelope(&law, &rates)?;
    check(&live)?;
    let mass = mass::posterior(&law, &rates, &live)?;
    check(&live)?;
    let risks = risk::evaluate(law.size(), &mass.blocks, problem, &live)?;
    check(&live)?;
    Ok(Reference {
        log_evidence: mass.log_evidence,
        counts: mass.counts,
        scenarios: mass.scenarios,
        probabilities: mass.probabilities,
        complements: mass.complements,
        minimum: risks.minimum,
        runner_up: risks.runner_up,
        risks: risks.supplied,
        work,
        bytes,
    })
}
