//! Standalone Verus root. The runtime compiles the same scalar decisions.

use vstd::prelude::*;
mod checks;
use checks::Disposition;

fn main() {}

#[verus_verify]
fn reservation_bound(used: usize, limit: usize) {
    let allowed = checks::available(used, limit);
    proof! {
        assert(allowed ==> used + 1 <= limit);
        assert(used >= limit ==> !allowed);
    }
}

#[verus_verify]
fn settled_cancel_never_delivers(ready: bool) {
    let after = checks::disposition(ready, true);
    proof! {
        assert(after != Disposition::Deliver);
        assert(!ready ==> after == Disposition::Retain);
        assert(ready ==> after == Disposition::Discard);
    }
}

#[verus_verify]
fn expiry_preserves_credit(cancelled: bool) {
    let before = checks::disposition(false, cancelled);
    let after = checks::disposition(true, cancelled);
    proof! {
        assert(before == Disposition::Retain);
        assert(after != Disposition::Retain);
        assert(!cancelled ==> after == Disposition::Deliver);
    }
}
