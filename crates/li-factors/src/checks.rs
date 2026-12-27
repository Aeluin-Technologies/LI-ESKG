//! Shared executable checks, compiled by both Cargo and Verus.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Append one coordinate to a row-major offset, last coordinate fastest.
/// Reject empty axes, out-of-range digits and arithmetic overflow.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    match result {
        Some(n) => digit < width && n == prefix * width + digit,
        None => digit >= width || prefix * width + digit > usize::MAX,
    },
))]
pub fn row_step(prefix: usize, width: usize, digit: usize) -> Option<usize> {
    if digit >= width {
        return None;
    }
    match prefix.checked_mul(width) {
        Some(base) => base.checked_add(digit),
        None => None,
    }
}

#[cfg(verus_keep_ghost)]
verus! {
    pub open spec fn fresh(consumed: bool, feedback: bool) -> bool {
        !(consumed || feedback)
    }
}

/// A canonical source must be a first use with no feedback ancestry.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures
    result == fresh(consumed, feedback),
))]
pub(super) fn independent(consumed: bool, feedback: bool) -> bool {
    !consumed && !feedback
}
