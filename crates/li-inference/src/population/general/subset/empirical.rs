//! Private decision research on equal-weight partition draws. The input
//! has no verified provenance. Never use these choices as approved identities.

use super::risk::{self, Best, Blocks, Costs};
use super::{
    Fallible, Invalid, MAX, Numeric, SolveError, agree, at, at_mut, canonical,
    check,
};

/// One preauthorized, complete roster of 2 to 12 observations.
pub struct Sample<'a> {
    /// Canonical draws with repeats, up to 8,192. Every draw counts once.
    pub draws: &'a [Vec<usize>],
    /// False merge penalty for asymmetric Binder.
    pub merge_cost: f64,
    /// False split penalty for asymmetric Binder.
    pub split_cost: f64,
    /// Maximum solver work.
    pub work: u64,
    /// Maximum solver bytes, excluding the bounded wire.
    pub bytes: u64,
}

/// Confidential optima for symmetric Binder, weighted Binder and normalized
/// VI in that order. Minimization is over the empirical distribution only.
#[derive(Debug, PartialEq)]
pub struct Optima {
    /// Minimum empirical risk over every action.
    pub minimum: [f64; 3],
    /// Cost of the next distinct action, including ties.
    pub runner_up: [f64; 3],
    /// Hypothetical canonical labels for unique minima only.
    pub labels: [Option<Vec<usize>>; 3],
    /// Deterministic work charge.
    pub work: u64,
    /// Deterministic workspace charge.
    pub bytes: u64,
}

fn validate(p: &Sample<'_>, live: &impl Fn() -> bool) -> Fallible<usize> {
    let n = p.draws.first().ok_or(Invalid)?.len();
    if !(2..=MAX).contains(&n) ||
        p.draws.len() > 8192 ||
        ![p.merge_cost, p.split_cost]
            .iter()
            .all(|v| (0.001..=1000.).contains(v))
    {
        return Err(Invalid);
    }
    for labels in p.draws {
        check(live)?;
        canonical(labels, n)?;
    }
    Ok(n)
}

fn reserve(p: &Sample<'_>, n: usize) -> Fallible<(u64, u64)> {
    // At most 3,928,769,280 units and 8,651,264 bytes after validation.
    let m = 1u64 << n;
    let traversals = 3u64.pow(n as u32);
    let n = n as u64;
    let d = p.draws.len() as u64;
    let work =
        128 * m * m + 256 * (n + 1) * traversals + 128 * n * (d + 1) + 65536;
    let bytes = 1024 * m + 512 * (d + 1) + 262144;
    if !(work..=1_000_000_000_000).contains(&p.work) ||
        !(bytes..=536_870_912).contains(&p.bytes)
    {
        return Err(SolveError::Budget);
    }
    Ok((work, bytes))
}

fn tally(
    p: &Sample<'_>,
    n: usize,
    live: &impl Fn() -> bool,
) -> Fallible<Vec<f64>> {
    let mut counts = vec![0usize; 1 << n];
    let mut total = 0;
    for labels in p.draws {
        check(live)?;
        total += labels.iter().max().ok_or(Invalid)? + 1;
        for mask in risk::masks(labels)? {
            *at_mut(&mut counts, mask)? += 1;
        }
    }
    let mut incident = [0usize; MAX];
    let mut sum = 0;
    for (mask, &count) in counts.iter().enumerate() {
        check(live)?;
        sum += count;
        for (i, value) in incident.iter_mut().take(n).enumerate() {
            if mask & (1 << i) != 0 {
                *value += count;
            }
        }
    }
    if sum != total || incident.iter().take(n).any(|&v| v != p.draws.len()) {
        return Err(Numeric);
    }
    // Integer-valued binary64 input keeps the ordered error counts exact
    // through block accumulation (at most D n²), even with repeated draws.
    Ok(counts.into_iter().map(|v| v as f64).collect())
}

fn recover(
    n: usize,
    j: usize,
    dp: &[[Best; 3]],
    loss: &[Costs],
    live: &impl Fn() -> bool,
) -> Fallible<Option<Vec<usize>>> {
    let mut mask = (1 << n) - 1;
    let root = at(&at(dp, mask)?, j)?;
    if root.second - root.first <= 1e-12 {
        return Ok(None);
    }
    let mut labels = vec![usize::MAX; n];
    let mut next = 0;
    while mask != 0 {
        check(live)?;
        let block = at(&at(dp, mask)?, j)?.block;
        if block & mask != block ||
            block.trailing_zeros() != mask.trailing_zeros()
        {
            return Err(Numeric);
        }
        for (i, id) in labels.iter_mut().enumerate() {
            if block & (1 << i) != 0 {
                *id = next;
            }
        }
        mask ^= block;
        next += 1;
    }
    canonical(&labels, n)?;
    agree(at(&risk::score(&labels, loss)?, j)?, root.first)?;
    Ok(Some(labels))
}

/// Minimize empirical losses over every partition without changing the
/// sampled law or making a release decision. The host must authorize the
/// complete population and protect all hypothetical labels.
///
/// # Errors
/// Invalid input, insufficient budget, cancellation or failed consistency
/// checks return no partial results.
pub fn minimize(p: &Sample<'_>, live: impl Fn() -> bool) -> Fallible<Optima> {
    check(&live)?;
    let n = validate(p, &live)?;
    check(&live)?;
    let (work, bytes) = reserve(p, n)?;
    check(&live)?;
    let counts = tally(p, n, &live)?;
    check(&live)?;
    let blocks = Blocks::Sample {
        counts: &counts,
        draws: p.draws.len(),
    };
    let loss = risk::table(n, blocks, p.merge_cost, p.split_cost, &live)?;
    check(&live)?;
    let dp = risk::optimize(&loss, &live)?;
    check(&live)?;
    let optimum = at(&dp, loss.len() - 1)?;
    let mut labels = [None, None, None];
    for (j, choice) in labels.iter_mut().enumerate() {
        check(&live)?;
        *choice = recover(n, j, &dp, &loss, &live)?;
    }
    check(&live)?;
    Ok(Optima {
        minimum: optimum.map(|x| x.first),
        runner_up: optimum.map(|x| x.second),
        labels,
        work,
        bytes,
    })
}
