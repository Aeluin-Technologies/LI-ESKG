//! Scalar decisions made under the lane's reservation lock and live fence.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    result == (used + 1 <= limit),
))]
pub(super) fn available(used: usize, limit: usize) -> bool {
    used < limit
}

/// Deliver still requires a successful worker outcome.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(PartialEq, Eq)]
pub(super) enum Disposition {
    Retain,
    Discard,
    Deliver,
}

#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    (result == Disposition::Retain) == !ready,
    (result == Disposition::Discard) == (ready && cancelled),
    (result == Disposition::Deliver) == (ready && !cancelled),
))]
pub(super) fn disposition(ready: bool, cancelled: bool) -> Disposition {
    if !ready {
        Disposition::Retain
    } else if cancelled {
        Disposition::Discard
    } else {
        Disposition::Deliver
    }
}
