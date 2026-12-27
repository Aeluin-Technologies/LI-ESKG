# L/2.2 local recovery protocol · reviewed single-owner profile

At 1f0251fe, FileJournal appends, syncs and then advances an independent head. The existing opener verifies an exact acknowledged prefix and refuses every extra byte. It does not reconcile a complete unacknowledged frame. The test anchors used for resolution have been volatile.

## Process interruption

The parent harness provisions a private test directory, a dedicated journal and a separate anchor file. Only a new copy of the exact Rust test binary under a designated test exits, without unwinding. Test-only hooks select a cut before append, after write before sync, after sync before anchor advancement, or after the independently synced anchor before acknowledgement. Exercise both acceptance and resolution. Claim a fresh writer only from a contiguous matching history. Before write, replay the previous prefix. In the two ahead cases ordinary open must quarantine and preserve the file. After committed anchor replay the operation exactly once. Never signal unrelated processes. The test owner binds a fixed synthetic generation and incarnation independently of the journal. Same-machine process loss does not test power loss, authenticated remote storage, kernel crashes or live authorization.

## Explicitly fenced reconciliation

Only the trusted owner may supply two independently authenticated full heads for exactly one L/2.2 file. The first is the current acknowledged anchor. The second is a separately approved exact successor for the same scope, generation, incarnation and writer epoch. No digest derived solely from the candidate file can authorize advancement. Approval must bind the predecessor digest, exact successor bytes, caller, all historical and current obligations, stable operation and destination. The owner fences revocation and competing access over the entire call. Refuse absent approval, stale anchors, epoch regression, overflow, arbitrary extra bytes, invalid transitions, rollback, profile changes and unverified outcomes.

Hold the exclusive file lock. Validate the entire candidate through normal bounded replay, checking equality to the acknowledged digest at the preceding cut and exact writer epoch on the last frame. Sync the file again before a single independent CAS from the acknowledged head to the validated successor with a fresh epoch. Never expose candidate history before confirmed advancement. If acknowledgement is lost, retry ordinary verified open first. Do not truncate, infer host delivery, dispatch effects or fabricate approval.

## Import boundary

No automatic conversion from 0.2.0 or L/2.0–2.1 to L/2.2. Legacy command history has no authenticated closed generation or complete deterministic read manifest. Import may only validate and stage restricted history for separate review. A same-profile offline verification pass must check the independent anchor, exact ordered frames and rebuilt indexes without advancing the source epoch or issuing authority. Require a fenced owner and an immutable source throughout. No fork, restored writer, live reader switch or migration publication is implied.

## Implementation and evidence

[The recovery port](../../crates/li-storage/src/ledger/frame/recovery.rs) exposes `reconcile_tail` for exactly one approved successor and `inspect_import` for private same-profile counts only. The latter rechecks the head after replay. The port depends on a trusted host for separate authentication, atomic confirmation, one-time consumption, cancellation and authorization across the complete call. Approval must be invalid after revocation, cancellation or loss of the writer epoch. No automatic retry follows an uncertain confirmation. Without an independently retained proposal, leave the file quarantined.

[Interruption tests](../../crates/li-storage/src/ledger/frame/interruption.rs) cover eight exits with a separate local fixture anchor. [Reconciliation tests](../../crates/li-storage/tests/history/resolution/reconciliation.rs) use a synthetic approval and compare the entire original file after refusal or confirmation. [Verus](../../crates/li-storage/proofs/README.md) checks successor arithmetic and fencing of the old epoch. None establishes physical media persistence, trusted production key custody, host availability, multi-owner safety or dispatch. Legacy conversion and import activation remain blocked.

## Optional retention before append

The L/2.2 writer fences its handle and calls `AnchorStore::retain_proposal` before the first byte of a new frame. The default does nothing and grants no right to confirm. An opting-in owner must durably bind both complete heads, the canonical frame bytes and the live request context. Refuse conflicting or expired intent. Failed retention or an uncertain reply leaves the handle fenced and the journal untouched. Ordinary advancement or any new writer claim invalidates prior intent. A retained proposal alone is never permission. Only a separate, live, single-use approval checked again inside the confirmation CAS can authorize reconciliation.
