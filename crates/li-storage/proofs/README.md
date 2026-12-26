# LI storage verification boundary

Run from the repository root with Bash, jq and Verus release
`0.2026.10.04.426d8b0` (commit `426d8b01e7ffb910a36c15e1f870ff985bb61eef`,
Rust 1.98.1). The checker verifies the reported version, required function
names and exact count. It uses the installed Verus distribution and its solver.
It assumes a trusted installation.

```sh
bash crates/li-storage/proofs/verify.sh
cargo test --locked -p li-storage --no-default-features
```

[The standalone root](../src/ledger/proof.rs) and Cargo's
[production ledger](../src/ledger.rs) both declare the same
[checks](../src/ledger/checks.rs) module. Only proof annotations and mathematical
specifications depend on `verus_keep_ghost`. The standalone root verifies
17 obligations including recursive termination. Each of seven isolated
mutations must fail a postcondition with one failed obligation. A compiler
error or skipped verification fails this gate. No CI wiring is assumed.

## Claims and assumptions

| Production boundary | Verified result | Refinement still required |
| --- | --- | --- |
| `MemoryLedger::apply` and `create_identity` call `issued` for transactions, identities, inference records, association and merge decisions, and materializations | For any finite trace of optional allocations, every historical allocation is at most the replay maximum. A successful checked increment exceeds every earlier key. Overflow yields no successor. | The trace assumes each committed allocation is supplied exactly once and reversals leave the maximum intact. No proof extracts that trace from map updates or verifies the runtime allocator. |
| `MemoryLedger::validate` calls `unissued` before admitting a materialization | Moving a key from live membership to its tombstone preserves its unavailability. | Assumes faithful membership, including replay after reversal. Staged duplicate detection and actual tombstone insertion are tested separately. |
| Merge support validation calls `supports` | Even if either lookup returns true, a merge cannot cite its own ID. | This checks a single edge. Lookup fidelity, invalidation of later supports, split partition coverage, graph acyclicity and closure traversal remain outside the proof. |
| L/2.2 historical lookup calls `visible` | Closing the predecessor at a successor cut never changes earlier visibility. Exactly the successor owns its starting cut. The adjacent intervals are disjoint and cover the original interval for a strictly later successor. | Assumes correct predecessor selection and correct recording coordinates. Authorization, map construction, correction basis and publication ordering require separate validation. |
| [Reconciliation](../src/ledger/frame/recovery.rs) calls `reconciled_epoch` | Only an exact checked successor with the current positive writer epoch can advance. The next epoch strictly increases and rejects the old writer and the same proposal. | Assumes the supplied coordinates match authenticated heads. Single-use approval, rereading the file, sync and atomic compare-and-swap remain outside the proof. |
| [Frame decode](../src/ledger/frame/codec.rs) calls `follows`. [Recovery](../src/ledger/frame.rs) calls `at_anchor` | By induction, accepted numeric prefixes have consecutive one-based sequences and positive writer epochs bounded by the trusted ceiling. Final admission requires exact sequence, no remaining or extra bytes and matching digest. | Assumes actual decoded coordinates, predecessor checks, complete streaming traversal, sound digest comparison and an independently authenticated monotone head. File locks, atomic anchor advancement, sync, generation authorization, cryptography and machine failures are outside the proof. |

[Boundary oracles](../src/ledger/tests/recovery.rs) compare the scalar
functions against ordered sets, widened arithmetic and tuple equality on
`0, 1, 2, u64::MAX - 1, u64::MAX` and all relevant Boolean inputs.
They also cover 930 reopened cuts, merge self-reference, withdrawal and
reversal. [File tests](../tests/frame.rs) exercise torn tails, changed
approvals, ambiguous writes, reordered frames and alternate valid histories.
These tests use local files and a test anchor. They do not qualify a host.
