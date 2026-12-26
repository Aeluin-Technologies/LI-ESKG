//! Sparse equality factors on canonical latent identities.
//!
//! This is the birth-only subset of the [finite](crate::finite) law. It
//! visits canonical prefixes directly, avoiding dense identity tables. For
//! existing identities, noise, outside support or relation variables use
//! the admitted finite model. Marginal Sum-Product output cannot be used to
//! reconstruct these worlds.
//!
//! The application supplies a closed, authorized observation set and
//! dependency-adjusted factors in nats. Selection, provenance, authority,
//! version pins, and any decision or publication remain application concerns.
//! Missing edges are neutral. They are never implicit exclusions.

#![deny(missing_docs, unsafe_code)]

mod model;
mod posterior;
mod search;

use crate::finite::SolveError;

/// Effect of an exact equality pattern on an ordered selection of axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Effect {
    /// Exclude every matching partition, regardless of other rewards.
    Forbid,
    /// Add this finite log weight once if the pattern matches.
    Energy(f64),
}

/// An n-ary compatibility rule. The application pins the axis order, for
/// example by event time rather than ingestion time. A return to a previous
/// identity across an intervening different identity has labels [0, 1, 0].
#[derive(Clone, Debug, PartialEq)]
pub struct Pattern {
    /// Two to sixteen distinct observation indices, in the chosen order.
    pub axes: Vec<usize>,
    /// Canonical labels within this selection, independent of global labels.
    pub labels: Vec<usize>,
    /// Hard or soft contribution if and only if all equalities match.
    pub effect: Effect,
}

/// A single closed cohort, indexed in the frozen input order.
///
/// Do not pass raw model probabilities or multiple votes sharing the same
/// evidence. The caller owns statistical interpretation and admission of
/// all contributions, including any population and source dependencies.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Problem {
    /// One to 256 approved observations.
    pub size: usize,
    /// Distinct undirected edges. Add the energy iff both labels are equal.
    pub pairs: Vec<(usize, usize, f64)>,
    /// Equalities required in every world.
    pub must_link: Vec<(usize, usize)>,
    /// Inequalities required in every world.
    pub cannot_link: Vec<(usize, usize)>,
    /// Ordered, potentially temporal equality patterns.
    pub patterns: Vec<Pattern>,
    /// Prior proportional to `exp(log_block_weight * number_of_blocks)`.
    /// Zero is uniform over partitions, not over the number of blocks.
    pub log_block_weight: f64,
}

/// Work and support limits. Exhaustion never returns an incomplete prefix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Search {
    /// Keep every feasible prefix up to the maximum beam width, or truncate.
    Exact {
        /// Work units for traversal and marginalization.
        work: usize,
    },
    /// Keep the most highly weighted prefixes with deterministic tie breaks.
    Beam {
        /// Work units for traversal and marginalization.
        work: usize,
        /// Positive width bounded by 65,536 and 1,048,576 / cohort size.
        width: usize,
        /// Requested upper bound on omitted mass, in [0, 1).
        tolerance: f64,
    },
}

/// Qualification of the joint distribution. This is not a decision policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Exhaustive, including a beam that never discarded a feasible prefix.
    Exact,
    /// Pruning occurred; the omitted mass bound meets the requested tolerance.
    ApproximateConverged,
    /// The bound cannot establish the requested accuracy.
    ApproximateUnconverged,
    /// Work or capacity exhausted. No probabilities are available.
    Truncated,
    /// All retained prefixes died after pruning. Feasibility is unknown.
    Abstained,
}

/// A mutually exclusive alternative, not a materialized identity.
#[derive(Clone, Debug, PartialEq)]
pub struct Partition {
    /// Zero-based labels assigned in order of first appearance within this
    /// row.
    pub labels: Vec<usize>,
    /// Joint probability conditional on the retained support.
    pub probability: f64,
}

/// A private staged result. Every marginal derives from the same joint law.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// Support and accuracy diagnostic.
    pub status: Status,
    /// Descending retained probability, ties in ascending label order.
    pub partitions: Vec<Partition>,
    /// All `(i, j, P[same])` for `i < j` in ascending lexicographic order.
    pub marginals: Vec<(usize, usize, f64)>,
    /// Conservative pruning error for any event, excluding floating-point
    /// normalization error. One if there is no result.
    pub omitted_mass_bound: f64,
    /// Charged traversal and marginalization units.
    pub work: usize,
}

/// Solve a closed, previously admitted cohort and check liveness throughout.
///
/// # Errors
///
/// Returns [SolveError::Invalid] for malformed terms or search parameters,
/// [SolveError::Budget] for admission or allocation limits,
/// [SolveError::Numeric] if the centered log-weight accumulation error
/// bound exceeds 1e-10 nat or a score or probability is unrepresentable,
/// [SolveError::Cancelled] on revocation, and [SolveError::Infeasible] only
/// if exhaustive hard exclusions prove that no world exists.
pub fn solve(
    problem: &Problem,
    search: Search,
    check: impl Fn() -> bool,
) -> Result<Report, SolveError> {
    solve_with(problem, search, None, check)
}

pub(crate) fn solve_with(
    problem: &Problem,
    search: Search,
    prior: Option<&dyn crate::registry::PartitionPrior>,
    check: impl Fn() -> bool,
) -> Result<Report, SolveError> {
    live(&check)?;
    let layers = model::compile(problem, prior, &check)?;
    let mut budget = search::Budget::new(search, problem.size)?;
    let result = search::run(&layers, &mut budget, &check)?;
    live(&check)?;
    Ok(result)
}

fn live(check: &impl Fn() -> bool) -> Result<(), SolveError> {
    if check() {
        Ok(())
    } else {
        Err(SolveError::Cancelled)
    }
}

pub mod review;
