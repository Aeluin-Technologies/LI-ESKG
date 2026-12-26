//! Standalone root. Verify with the pinned factors harness.
use vstd::prelude::*;

mod checks;

fn main() {}

#[verus_verify]
fn bounded_offset(prefix: usize, count: usize, width: usize, digit: usize) {
    let result = checks::row_step(prefix, width, digit);
    proof! {
        if prefix<count && digit<width && count*width<=usize::MAX {
            assert(prefix*width + digit < count*width) by(nonlinear_arith)
                requires prefix<count, digit<width;
            match result {
                Some(offset)=>assert(offset<count*width),
                None=>assert(false),
            }
        }
    }
}

#[verus_verify]
fn no_reinforcement(consumed: bool, feedback: bool) {
    let result = checks::independent(consumed, feedback);
    proof! {
        assert(consumed ==> !result);
        assert(feedback ==> !result);
    }
}

verus! {
    spec fn accepted(trace: Seq<(nat, bool)>) -> bool
        decreases trace.len()
    {
        trace.len() == 0 || {
            let prior = trace.drop_last();
            accepted(prior) && checks::fresh(
                exists|i: int| 0 <= i < prior.len() && #[trigger] prior[i].0 == trace.last().0,
                trace.last().1,
            )
        }
    }

    proof fn unique(trace: Seq<(nat, bool)>, i: int, j: int)
        requires accepted(trace), 0 <= i <= j < trace.len(),
        ensures !trace[j].1, i < j ==> trace[i].0 != trace[j].0,
        decreases trace.len()
    {
        let prior = trace.drop_last();
        if i < j {
            assert(prior[i] == trace[i]);
        }
        if j < prior.len() {
            assert(prior[j] == trace[j]);
            unique(prior, i, j);
        } else {
            assert(trace.last() == trace[j]);
        }
    }
}
