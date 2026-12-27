//! Standalone Verus root. Cargo imports the same checks from ledger.rs.

use vstd::prelude::*;

mod checks;

fn main() {}

#[verus_verify]
fn reversal_is_not_fresh(live: bool, reverted: bool) {
    let before = checks::unissued(live, reverted);
    let after = checks::unissued(false, reverted || live);
    proof! {
        assert(before == after);
        assert(live ==> !after);
    }
}

#[verus_verify]
fn merge_cannot_support_itself(id: u64, current: bool, staged: bool) {
    let accepted = checks::supports(id, id, current, staged);
    proof! { assert(!accepted); }
}

#[verus_verify]
fn confirmed_head_is_exact(
    actual: u64,
    expected: u64,
    bytes: u64,
    extra: bool,
    digest: bool,
) {
    let accepted = checks::at_anchor(actual, expected, bytes, extra, digest);
    proof! {
        assert(actual < expected || actual > expected ==> !accepted);
        assert(accepted ==> bytes == 0 && !extra && digest);
    }
}

#[verus_verify]
fn replay_step_is_monotone(prior: u64, id: u64, historical: u64) {
    let high = checks::issued(prior, id);
    let next = high.checked_add(1);
    proof! {
        assert(high >= prior && high >= id);
        assert(historical <= prior ==> historical <= high);
        match next {
            Some(n) => {
                assert(n > prior && n > id);
                assert(historical <= prior ==> historical < n);
            },
            None => assert(high == u64::MAX),
        }
    }
}

verus! {

// A non-issuing step includes reversal. Historical keys are never removed.
spec fn maximum(trace: Seq<Option<u64>>) -> u64
    decreases trace.len(),
{
    if trace.len() == 0 {
        0
    } else {
        let prior = maximum(trace.drop_last());
        match trace.last() {
            Some(id) => checks::advance(prior, id),
            None => prior,
        }
    }
}

proof fn all_time_issuance(trace: Seq<Option<u64>>, index: int, id: u64)
    requires
        0 <= index < trace.len(),
        trace[index] == Some(id),
    ensures
        id <= maximum(trace),
    decreases trace.len(),
{
    let prefix = trace.drop_last();
    if index < prefix.len() {
        assert(prefix[index] == trace[index]);
        all_time_issuance(prefix, index, id);
        assert(maximum(prefix) <= maximum(trace));
    } else {
        assert(trace.last() == Some(id));
    }
}

spec fn last_seq(frames: Seq<(u64, u64)>) -> u64 {
    if frames.len() == 0 {
        0
    } else {
        frames.last().0
    }
}

spec fn last_epoch(frames: Seq<(u64, u64)>) -> u64 {
    if frames.len() == 0 {
        0
    } else {
        frames.last().1
    }
}

spec fn contiguous(frames: Seq<(u64, u64)>, ceiling: u64) -> bool
    decreases frames.len(),
{
    frames.len() == 0 || {
        let prefix = frames.drop_last();
        contiguous(prefix, ceiling) && checks::successor(
            last_seq(prefix),
            last_seq(frames),
            last_epoch(prefix),
            last_epoch(frames),
            ceiling,
        )
    }
}

proof fn replay_frontier(frames: Seq<(u64, u64)>, ceiling: u64)
    requires
        contiguous(frames, ceiling),
    ensures
        last_seq(frames) == frames.len(),
        forall|i: int|
            0 <= i < frames.len() ==> (#[trigger] frames[i].0 == i + 1 && 0 < frames[i].1
                <= last_epoch(frames) <= ceiling),
    decreases frames.len(),
{
    if frames.len() > 0 {
        let prefix = frames.drop_last();
        replay_frontier(prefix, ceiling);
        assert forall|i: int| 0 <= i < frames.len() implies (#[trigger] frames[i].0 == i + 1 && 0
            < frames[i].1 <= last_epoch(frames) <= ceiling) by {
            if i < prefix.len() {
                assert(frames[i] == prefix[i]);
            } else {
                assert(frames[i] == frames.last());
            }
        }
    }
}

} // verus!

#[verus_verify]
fn administrative_supersession(begin: u64, successor: u64, cut: u64) {
    let before = checks::visible(begin, None, cut);
    let prior = checks::visible(begin, Some(successor), cut);
    let current = checks::visible(successor, None, cut);
    proof! {
        assert(!(prior && current));
        assert(cut < successor ==> prior == before);
        assert(begin < successor ==> before == (prior || current));
        assert(cut == successor ==> !prior && current);
    }
}

#[verus_verify]
fn successor_fences_old_writer(
    sequence: u64,
    proposed: u64,
    epoch: u64,
    writer: u64,
) {
    if let Some(claim) =
        checks::reconciled_epoch(sequence, proposed, epoch, writer)
    {
        let replay =
            checks::reconciled_epoch(proposed, proposed, claim, writer);
        let stale =
            checks::reconciled_epoch(sequence, proposed, claim, writer);
        proof! {
            assert(claim > epoch);
            assert(proposed > sequence);
            assert(replay.is_none());
            assert(stale.is_none());
        }
    }
}
