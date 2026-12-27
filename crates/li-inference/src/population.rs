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

pub mod general;
mod kernel;
pub mod latent;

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
    solve(
        (selection, n),
        background,
        edges,
        queries,
        budget,
        live,
        None,
    )
}

/// Research-only grouped pair-energy kernel. Return the number of
/// destination terms evaluated alongside the sample. Identical conditional
/// law in exact arithmetic, different random tape. Never replay this under
/// the historical population-gibbs/v1 algorithm key.
///
/// # Errors
/// As for [sample], with additional workspace for size buckets.
pub fn sample_grouped(
    selection: Selection,
    n: usize,
    background: f64,
    edges: &[(usize, usize, f64)],
    queries: &[(usize, usize)],
    budget: Budget,
    live: impl Fn() -> bool,
) -> Result<(Report, u64), SolveError> {
    let mut terms = 0;
    let report = solve(
        (selection, n),
        background,
        edges,
        queries,
        budget,
        live,
        Some(&mut terms),
    )?;
    Ok((report, terms))
}

fn solve(
    (selection, n): (Selection, usize),
    background: f64,
    edges: &[(usize, usize, f64)],
    queries: &[(usize, usize)],
    budget: Budget,
    live: impl Fn() -> bool,
    mut visits: Option<&mut u64>,
) -> Result<Report, SolveError> {
    if !live() {
        return Err(SolveError::Cancelled);
    }
    PopulationPin::new(selection, n).map_err(|_| Invalid)?;
    let (work, bytes) = budget
        .reservation(n, edges.len(), queries.len())
        .ok_or(SolveError::Budget)?;
    // High-water bucket capacities sum to at most n(2 + log n).
    // Keep the conservative dense work charge for admission.
    let bytes = if visits.is_some() {
        bytes + 4096 + 256 * n as u64
    } else {
        bytes
    };
    if bytes > budget.bytes {
        return Err(SolveError::Budget);
    }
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
        let mut bins = if visits.is_some() {
            Some(kernel::grouped::Bins::new(&state)?)
        } else {
            None
        };
        for iteration in 0..budget.burn + budget.draws {
            let save = iteration >= budget.burn;
            let tally = save.then_some(summary.chain.as_mut_slice());
            if let Some(b) = bins.as_mut() {
                b.sweep(&mut state, &graph, &rates, &mut rng, tally, &live)?;
            } else {
                state.sweep(&graph, &rates, &mut rng, tally, &live)?;
            }
            if save {
                let (world, log_weight) = state.snapshot(&graph, &rates)?;
                worlds.push(world);
                log_weights.push(log_weight);
            }
        }
        if let (Some(t), Some(b)) = (visits.as_deref_mut(), bins) {
            *t += b.visits;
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
