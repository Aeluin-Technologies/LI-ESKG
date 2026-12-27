//! X3. Conditional probabilities given the partition of all other rows.
//! See docs/general/PairConditionProtocol.md. No authentication of draws,
//! journal access, candidate restriction or publication rights.

mod cache;
mod extended;
mod placements;

use super::{
    Fallible, Invalid, Law, MAX, ModelError, Numeric, PopulationPin,
    Projection, Rates, Selection, SolveError, Sum, agree, at, at_mut,
    canonical, check, envelope, mass, positive, risk,
};

/// Host-authorized typed roster and equally weighted canonical worlds.
/// The caller must fence the projection, selection, draw order and queries.
pub struct Observation<'a> {
    /// Full observations, including both endpoints of every pair.
    pub projection: &'a Projection,
    /// Explicit registry selection evaluated at the full size.
    pub selection: Selection,
    /// Retained partitions. Preserve repeats and original draw order.
    pub draws: &'a [Vec<usize>],
    /// Sorted, distinct upper-triangle pairs.
    pub queries: &'a [(usize, usize)],
    /// Solver work ceiling, excluding bounded compilation and transport.
    pub work: u64,
    /// Solver memory ceiling in bytes.
    pub bytes: u64,
}

/// Confidential conditional link and separation probabilities.
#[derive(PartialEq)]
pub struct Series {
    /// One pair of positive probabilities per draw then per query.
    pub tails: Vec<(f64, f64)>,
    /// Reserved work.
    pub work: u64,
    /// Reserved storage.
    pub bytes: u64,
}

impl std::fmt::Debug for Series {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("Series").finish_non_exhaustive()
    }
}

fn reserve(
    p: &Observation<'_>,
    live: &impl Fn() -> bool,
) -> Fallible<(u64, u64)> {
    let n = p.projection.observations.rows.len();
    let h = p.projection.states.len();
    let t = p.projection.scenarios.len();
    let d = p.draws.len();
    let q = p.queries.len();
    if !(2..=864).contains(&n) ||
        !(1..=64).contains(&h) ||
        !(1..=4).contains(&t) ||
        p.projection.classes.len() != h ||
        !(1..=8192).contains(&d) ||
        !(1..=66).contains(&q) ||
        !super::super::pairs(n, p.queries)
    {
        return Err(Invalid);
    }
    PopulationPin::new(p.selection, n).map_err(|_| Invalid)?;
    if d * q > 300_000 || d * n > 1_000_000 {
        return Err(SolveError::Budget);
    }
    let m = if n <= MAX { 1u64 << n } else { 0 };
    let (n, h, t, d, q) = (n as u64, h as u64, t as u64, d as u64, q as u64);
    // Each term is bounded by the independent dimensions above, even
    // before applying the joint product limits and the caller ceilings.
    let charge = |terms: &[u64]| {
        terms
            .iter()
            .copied()
            .try_fold(0u64, u64::checked_add)
            .ok_or(SolveError::Budget)
    };
    let work = charge(&[
        65536,
        128 * m * (n + 1) * (h + 1) * t,
        128 * d * (q + 1) * (n + 1) * (h + 1) * t,
        128 * (n + q + d),
    ])?;
    let bytes = charge(&[
        1048576,
        64 * m * (t + 1),
        128 * n * (h + 1) * (t + 1),
        32 * d * (n + 1),
        128 * d * q,
        4096 * (n + q + t),
    ])?;
    if !(work..=1_000_000_000_000).contains(&p.work) ||
        !(bytes..=536870912).contains(&p.bytes)
    {
        return Err(SolveError::Budget);
    }
    for labels in p.draws {
        check(live)?;
        canonical(labels, n as usize)?;
    }
    Ok((work, bytes))
}

/// Sum over the joint reassignment of both observations and the entire
/// scenario mixture. The reduced partition is a conditioning event only.
///
/// # Errors
/// Invalid inputs, unsupported numerical range, resource excess and
/// cancellation withhold the entire series.
pub fn integrate(
    p: &Observation<'_>,
    live: impl Fn() -> bool,
) -> Fallible<Series> {
    check(&live)?;
    let (work, bytes) = reserve(p, &live)?;
    check(&live)?;
    let law = p.projection.compile_checked(&live).map_err(|e| match e {
        ModelError::Cancelled => SolveError::Cancelled,
        ModelError::Mass => Numeric,
        _ => Invalid,
    })?;
    check(&live)?;
    let rates = Rates::new(p.selection.prior, law.size())?;
    let mut tails = Vec::with_capacity(p.draws.len() * p.queries.len());
    if law.size() <= MAX {
        cache::collect(p, &law, &rates, &mut tails, &live)?;
    } else {
        extended::collect(p, &law, &rates, &mut tails, &live)?;
    }
    check(&live)?;
    if tails.len() != p.draws.len() * p.queries.len() {
        return Err(Invalid);
    }
    Ok(Series { tails, work, bytes })
}
