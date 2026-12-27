//! Scalar ledger decisions compiled by both Cargo and Verus.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {

pub open spec fn advance(prior: u64, id: u64) -> u64 {
    if id > prior {
        id
    } else {
        prior
    }
}

pub open spec fn successor(
    prior: u64,
    next: u64,
    prior_epoch: u64,
    epoch: u64,
    ceiling: u64,
) -> bool {
    next == prior + 1 && 0 < epoch && prior_epoch <= epoch <= ceiling
}

} // verus!
/// Retain every committed allocation, independently of live membership.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    result == advance(prior, id),
))]
pub(super) fn issued(prior: u64, id: u64) -> u64 {
    if id > prior { id } else { prior }
}

/// A merge may cite only distinct current or staged associations.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    result == (merge != association && (current || staged)),
))]
pub(super) fn supports(
    merge: u64,
    association: u64,
    current: bool,
    staged: bool,
) -> bool {
    merge != association && (current || staged)
}

/// Admit one contiguous frame from a nondecreasing, claimed writer epoch.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    result == successor(prior, next, prior_epoch, epoch, ceiling),
))]
pub(super) fn follows(
    prior: u64,
    next: u64,
    prior_epoch: u64,
    epoch: u64,
    ceiling: u64,
) -> bool {
    prior.checked_add(1) == Some(next) &&
        epoch != 0 &&
        epoch >= prior_epoch &&
        epoch <= ceiling
}

/// Require exact length, final sequence and digest before writer acquisition.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    result == (observed == trusted && remaining == 0 && !extra && digest),
))]
pub(super) fn at_anchor(
    observed: u64,
    trusted: u64,
    remaining: u64,
    extra: bool,
    digest: bool,
) -> bool {
    observed == trusted && remaining == 0 && !extra && digest
}

/// Live and retired effect keys are equally unavailable for reissuance.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    result == !(live || reverted),
))]
pub(super) fn unissued(live: bool, reverted: bool) -> bool {
    !live && !reverted
}

/// Resolve a recording cut without incrementing an inclusive boundary.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    result == (begin <= cut && match end { Some(close) => cut < close, None => true }),
))]
pub(super) fn visible(begin: u64, end: Option<u64>, cut: u64) -> bool {
    match end {
        Some(close) => begin <= cut && cut < close,
        None => begin <= cut,
    }
}

/// Only one contiguous successor from the last claimed writer is eligible.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    match result {
        Some(n) => sequence + 1 == proposed && epoch > 0 && epoch == writer && n == epoch + 1,
        None => sequence + 1 != proposed || epoch == 0 || writer != epoch || epoch == u64::MAX,
    },
))]
pub(super) fn reconciled_epoch(
    sequence: u64,
    proposed: u64,
    epoch: u64,
    writer: u64,
) -> Option<u64> {
    if sequence.checked_add(1) == Some(proposed) &&
        epoch != 0 &&
        writer == epoch
    {
        epoch.checked_add(1)
    } else {
        None
    }
}
