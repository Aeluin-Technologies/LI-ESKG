//! Finite shared-scenario inference. Neither a request nor its output
//! authorizes data access, a scientific receipt or a publication.

pub mod decision;
mod exact;
pub mod feasibility;
pub mod independent;
pub mod key;
pub mod large;
pub mod learning;
mod literal;
mod moves;
pub mod nested;
mod sampler;
pub mod study;
pub mod subset;
pub mod token;
pub mod truth;

use li_core::dependence::Law;
use li_core::partition::Selection;
use li_core::population::{Budget, PopulationPin, Report};

use super::{Marginals, Rates, Stream, at, at_mut, incident};
use crate::finite::SolveError::{self, Invalid, Numeric};

type Fallible<T> = Result<T, SolveError>;

/// Transition or enumeration algorithm. All use the same marginal law.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Method {
    /// Enumerate canonical partitions through eight observations.
    Exact,
    /// Retain the trajectory of each occupied block.
    Auxiliary,
    /// Retain a proper coarsening of each trajectory.
    Partial,
    /// Marginalize block trajectories in the update.
    Collapsed,
    /// Collapsed sweep followed by an anchored Metropolis move.
    UniformSplit,
    /// Fixed guide mixture with full anchor support.
    GuidedSplit,
    /// Marginalize trajectories using an indexed destination sampler.
    IndexedCollapsed,
    /// Integrate the partition during a history sweep and redraw all
    /// blocks. Only for explicit finite zero-discount DP and M-EP.
    TrajectoryReseat,
}

impl Method {
    /// Stable identifier within the v2 research protocol.
    pub fn key(&self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Auxiliary => "auxiliary",
            Self::Partial => "partial",
            Self::Collapsed => "collapsed",
            Self::UniformSplit => "uniform_split",
            Self::GuidedSplit => "guided_split",
            Self::IndexedCollapsed => "indexed_collapsed",
            Self::TrajectoryReseat => "trajectory_reseat",
        }
    }
}

/// Frozen execution settings over one authorized roster.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    /// Prior and parameters. No implicit default.
    pub selection: Selection,
    /// Limits and replay controls.
    pub budget: Budget,
    /// Chosen algorithm.
    pub method: Method,
    /// Sorted unique upper-triangle conditional queries.
    pub queries: &'a [(usize, usize)],
    /// Sorted unique upper-triangle proposal guides, never exclusions.
    pub guides: &'a [(usize, usize)],
}

/// Research distribution. Keep empirical and conditional estimators separate.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// Canonical worlds, centered target scores and conditional pair tails.
    pub report: Report,
    /// Normalized posterior masses or equal weights with repeats retained.
    pub masses: Vec<f64>,
    /// Global scenario per draw, empty for exact enumeration.
    pub scenarios: Vec<usize>,
    /// Attempted splits including warmup.
    pub proposed_splits: usize,
    /// Attempted merges including warmup.
    pub proposed_merges: usize,
    /// Successful splits including warmup.
    pub accepted_splits: usize,
    /// Successful merges including warmup.
    pub accepted_merges: usize,
}

fn check(live: &impl Fn() -> bool) -> Fallible<()> {
    if live() {
        Ok(())
    } else {
        Err(SolveError::Cancelled)
    }
}

fn log_prior(labels: &[usize], rates: &Rates) -> Fallible<f64> {
    let mut counts = vec![0usize; labels.len()];
    let (mut k, mut score) = (0, 0.);
    for &slot in labels {
        let s = at_mut(&mut counts, slot)?;
        score += if *s == 0 {
            k += 1;
            at(&rates.birth, k - 1)?
        } else {
            at(&rates.join, *s)?
        };
        *s += 1;
    }
    Ok(score)
}

fn score(law: &Law, labels: &[usize], rates: &Rates) -> Fallible<f64> {
    let value = log_prior(labels, rates)? +
        law.centered_integrated(labels).map_err(|_| Numeric)?;
    value.is_finite().then_some(value).ok_or(Numeric)
}

fn pairs(n: usize, p: &[(usize, usize)]) -> bool {
    p.len() <= 524288 &&
        p.len() <= n * (n - 1) / 2 &&
        p.iter().all(|&(i, j)| i < j && j < n) &&
        p.windows(2).all(|w| w.first() < w.last())
}

fn reserve(law: &Law, r: &Request<'_>) -> Fallible<(u64, u64, usize)> {
    if r.method == Method::TrajectoryReseat {
        return sampler::reseat::reserve(law, r);
    }
    reserve_shape(
        law.size() as u64,
        law.states() as u64,
        law.scenarios() as u64,
        r,
    )
}

fn reserve_shape(
    n: u64,
    h: u64,
    t: u64,
    r: &Request<'_>,
) -> Fallible<(u64, u64, usize)> {
    let b = r.budget;
    let q = r.queries.len() as u64;
    let m = r.guides.len() as u64;
    if n > 864 ||
        !(1..=64).contains(&h) ||
        !(1..=16).contains(&t) ||
        !(2..=8).contains(&b.chains) ||
        !(1..=4096).contains(&b.burn) ||
        !(2..=1024).contains(&b.draws) ||
        b.work > 1_000_000_000_000 ||
        b.bytes > 536_870_912
    {
        return Err(SolveError::Budget);
    }
    // Products are bounded by the independent ceilings above, even for
    // hostile caller-supplied budgets. Charge both query orientations.
    let (draws, work) = if r.method == Method::Exact {
        let count =
            exact::count(n as usize).map_err(|_| SolveError::Budget)? as u64;
        (count, count * (16 * n * h * t + 16 * n + 4 * q))
    } else {
        let draws = (b.draws * b.chains) as u64;
        let sweeps = draws + (b.burn * b.chains) as u64;
        (
            draws,
            sweeps * (n * n * (h + 2) + 16 * n * h * t + 32 * n + 4 * q),
        )
    };
    let bytes = 16384 +
        512 * n +
        64 * n * h * t +
        192 * q +
        32 * m +
        draws * (8 * n + 96);
    let work = work + m + q + n * h * t;
    if work > b.work || bytes > b.bytes {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes, draws as usize))
}

/// Solve on a preauthorized finite projection. The caller must fence use
/// and revalidate rights after completion.
///
/// # Errors
/// Invalid support or references, exhausted resources, numerical loss,
/// cancellation or withdrawal of authority withhold the entire result.
pub fn infer(
    law: &Law,
    request: &Request<'_>,
    live: impl Fn() -> bool,
) -> Fallible<Run> {
    infer_inner(law, request, live, &mut study::Supplement::default())
}

fn infer_inner(
    law: &Law,
    request: &Request<'_>,
    live: impl Fn() -> bool,
    supplement: &mut study::Supplement<'_>,
) -> Fallible<Run> {
    check(&live)?;
    let n = law.size();
    PopulationPin::new(request.selection, n).map_err(|_| Invalid)?;
    if !pairs(n, request.queries) ||
        !pairs(n, request.guides) ||
        (request.method == Method::Partial &&
            !(2..law.states()).contains(&law.classes()))
    {
        return Err(Invalid);
    }
    check(&live)?;
    if request.method == Method::IndexedCollapsed {
        let out = large::indexed(law, request, &live)?;
        check(&live)?;
        return Ok(out);
    }
    let (work, bytes, count) = reserve(law, request)?;
    let work = work + supplement.extra_work;
    let bytes = bytes + supplement.extra_bytes;
    if work > request.budget.work || bytes > request.budget.bytes {
        return Err(SolveError::Budget);
    }
    supplement
        .conditional
        .reserve_exact(count * supplement.monitor.len());
    let rates = Rates::new(request.selection.prior, n)?;
    let mut run = Run {
        report: Report {
            worlds: Vec::with_capacity(count),
            log_weights: Vec::with_capacity(count),
            probabilities: vec![],
            complements: vec![],
            max_gap: 0.,
            work,
            bytes,
        },
        masses: Vec::with_capacity(count),
        scenarios: Vec::with_capacity(count),
        proposed_splits: 0,
        proposed_merges: 0,
        accepted_splits: 0,
        accepted_merges: 0,
    };
    if request.method == Method::Exact {
        exact::enumerate(
            law,
            request,
            &rates,
            &mut run,
            &live,
            supplement.rows,
        )?;
    } else {
        sampler::sample(law, request, &rates, &mut run, &live, supplement)?;
    }
    if request.method == Method::TrajectoryReseat &&
        !run.report.valid(n, request.queries.len(), request.budget)
    {
        return Err(Numeric);
    }
    check(&live)?;
    Ok(run)
}

pub use exact::log_evidence;
