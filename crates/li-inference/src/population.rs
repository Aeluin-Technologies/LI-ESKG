//! Bounded global Gibbs sampling over one authorized population.
//!
//! All occupied blocks can receive any row, even across disconnected
//! evidence components. Only requested pairs incur diagnostic storage.
//! The invariant law in exact arithmetic is proportional to the registered
//! prior times exp(sum of within-block pair energies). The finite run uses
//! f64 and 53-bit categorical draws. Rare events can lie below sampling
//! resolution even when the conditional tail estimate remains positive.
//! Neither mixing nor omitted mass is certified.
#![deny(unsafe_code, missing_docs)]

mod kernel;

use li_core::partition::Selection;
use li_core::population::{Budget, PopulationPin, Report};

use self::kernel::{Rates, State, Stream};
use crate::finite::SolveError::{self, Invalid, Numeric};

fn at<T: Copy>(a: &[T], i: usize) -> Result<T, SolveError> {
    a.get(i).copied().ok_or(Invalid)
}
fn at_mut<T>(a: &mut [T], i: usize) -> Result<&mut T, SolveError> {
    a.get_mut(i).ok_or(Invalid)
}

struct Graph {
    background: f64,
    edges: Vec<Vec<(usize, f64)>>,
    queries: Vec<Vec<(usize, usize)>>,
}

// Count before expanding so even a star only allocates two entries per
// pair. Lexicographic ordering gives duplicate detection in constant space.
fn incident<T: Copy>(
    n: usize,
    pairs: impl Iterator<Item = (usize, usize, T)> + Clone,
) -> Result<Vec<Vec<(usize, T)>>, SolveError> {
    let mut degree = vec![0usize; n];
    let mut prev = None;
    for (i, j, _) in pairs.clone() {
        if i >= j || j >= n || prev.is_some_and(|p| p >= (i, j)) {
            return Err(Invalid);
        }
        prev = Some((i, j));
        *at_mut(&mut degree, i)? += 1;
        *at_mut(&mut degree, j)? += 1;
    }
    let mut rows: Vec<Vec<(usize, T)>> =
        degree.into_iter().map(Vec::with_capacity).collect();
    for (i, j, v) in pairs {
        at_mut(&mut rows, i)?.push((j, v));
        at_mut(&mut rows, j)?.push((i, v));
    }
    Ok(rows)
}

fn reserve(
    n: usize,
    m: usize,
    q: usize,
    b: Budget,
) -> Result<(u64, u64), SolveError> {
    if !b.valid() || m > 1_000_000 || q > 1_000_000 {
        return Err(SolveError::Budget);
    }
    // n and controls have already passed bounded population admission.
    // Charge a full slot scan per site (including empty slots), incidence
    // visits for updates and scores, order, labels and occupancy summaries.
    let (n, m, q) = (n as u64, m as u64, q as u64);
    let draws = b.draws as u64 * b.chains as u64;
    let sweeps = draws + b.burn as u64 * b.chains as u64;
    let work = sweeps * (n * n + 8 * n + 4 * m + 2 * q);
    // Upper envelope of vector payloads including inputs, scratch, and
    // return values on 64-bit targets. Excludes allocator overhead, stack
    // and any host copies, codecs, or downstream processing.
    let bytes = 4096 + 224 * n + 96 * m + 128 * q + (8 * n + 32) * draws;
    if work > b.work || bytes > b.bytes {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes))
}

struct Marginals {
    chain: Vec<(f64, f64)>,
    total: Vec<(f64, f64)>,
    range: Vec<(f64, f64)>,
}
impl Marginals {
    fn new(q: usize) -> Self {
        Self {
            chain: vec![(0., 0.); q],
            total: vec![(0., 0.); q],
            range: vec![(1., 0.); q],
        }
    }

    fn finish_chain(&mut self, draws: usize) -> Result<(), SolveError> {
        for ((sums, bounds), current) in self
            .total
            .iter_mut()
            .zip(&mut self.range)
            .zip(&mut self.chain)
        {
            let (yes, no) = *current;
            let mass = yes + no;
            if !yes.is_normal() ||
                !no.is_normal() ||
                (mass - 2. * draws as f64).abs() > 1e-10 * mass
            {
                return Err(Numeric);
            }
            let p = yes / mass;
            bounds.0 = bounds.0.min(p);
            bounds.1 = bounds.1.max(p);
            sums.0 += yes;
            sums.1 += no;
            *current = (0., 0.);
        }
        Ok(())
    }
}

/// Sample from the selected law with finite background contribution for
/// every unmeasured pair. Supplied energies replace that contribution.
/// Edges and queries must each be strictly sorted upper triangle pairs.
/// Worlds are canonical labels in chain-major, then draw-major order.
/// Repeated samples retain their frequency. Log weights are unnormalized
/// target scores up to one common constant at this roster size. The two
/// conditional tails are separate estimates in query order. Maximum gap
/// is zero by convention when no query was requested.
///
/// # Errors
/// Invalid inputs, exhausted budgets, unrepresentable weights or withdrawn
/// authority abort the complete request. The caller must fence any release.
pub fn sample(
    selection: Selection,
    n: usize,
    background: f64,
    edges: &[(usize, usize, f64)],
    queries: &[(usize, usize)],
    budget: Budget,
    live: impl Fn() -> bool,
) -> Result<Report, SolveError> {
    if !live() {
        return Err(SolveError::Cancelled);
    }
    PopulationPin::new(selection, n).map_err(|_| Invalid)?;
    let (work, bytes) = reserve(n, edges.len(), queries.len(), budget)?;
    if !background.is_finite() ||
        background.abs() > 256. ||
        edges.iter().any(|e| !e.2.is_finite() || e.2.abs() > 256.)
    {
        return Err(Invalid);
    }
    let graph = Graph {
        background,
        edges: incident(
            n,
            edges.iter().map(|&(i, j, v)| (i, j, v - background)),
        )?,
        queries: incident(
            n,
            queries
                .iter()
                .enumerate()
                .map(|(index, &(i, j))| (i, j, index)),
        )?,
    };
    let rates = Rates::new(selection.prior, n)?;
    let mut rng = Stream(budget.seed);
    let count = budget.chains * budget.draws;
    let mut worlds = Vec::with_capacity(count);
    let mut log_weights = Vec::with_capacity(count);
    let mut summary = Marginals::new(queries.len());
    for width in 1..=budget.chains {
        let mut state = State::new(n, width, &mut rng)?;
        for _ in 0..budget.burn {
            state.sweep(&graph, &rates, &mut rng, None, &live)?;
        }
        for _ in 0..budget.draws {
            state.sweep(
                &graph,
                &rates,
                &mut rng,
                Some(&mut summary.chain),
                &live,
            )?;
            let (world, log_weight) = state.snapshot(&graph, &rates)?;
            worlds.push(world);
            log_weights.push(log_weight);
        }
        summary.finish_chain(budget.draws)?;
    }
    let max_gap = summary.range.iter().map(|&(a, b)| b - a).fold(0., f64::max);
    let mut probabilities = Vec::with_capacity(queries.len());
    let mut complements = Vec::with_capacity(queries.len());
    for (yes, no) in summary.total {
        let p = yes / (yes + no);
        let q = no / (yes + no);
        if !p.is_normal() || !q.is_normal() {
            return Err(Numeric);
        }
        probabilities.push(p);
        complements.push(q);
    }
    if !live() {
        return Err(SolveError::Cancelled);
    }
    Ok(Report {
        worlds,
        log_weights,
        probabilities,
        complements,
        max_gap,
        work,
        bytes,
    })
}
