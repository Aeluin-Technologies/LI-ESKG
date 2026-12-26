# LI-ESKG v2 implementation roadmap

Draft LI/2.0. No implementation, measured gain, proof, migration or release is implied. Preserve the [paper](../../papers/paper.pdf), the 0.2.0 reader, existing public APIs and the characterization suite at `99571d2`. New callers opt in by capability. Develop after specification review in three isolated signed branches and worktrees. Every slice starts with its failing witness and ends with a reviewable commit and recorded verification.

## Exclusive ownership

| Lane | Write scope | Handoff |
| --- | --- | --- |
| LI-D1 collective inference | `crates/li-factors/`, `crates/li-inference/`, `crates/li-core/src/{inference,probability,decision}.rs` and their new child modules | Checked manifest, provider budget API, component solver, coherent alternatives, feasible action plan. No persistent ID allocation. |
| LI-D2 durable ledger | `crates/li-storage/`, `crates/li-core/src/{command,history,identity,ids,host}.rs` and their new child modules | Validated operation and revision records, compare-and-append, recovery, outbox reconciliation. No solver invocation. |
| LI-D3 performance and host contracts | `crates/li-runtime/`, `crates/li-workspace/`, `crates/li-model/`, `python/`, `benchmarks/`, remaining li-core files, root manifests, lockfile, CI and proof harness entry point | Shared reference, scope and generation types, composition, binding, scheduling, benchmark harness and integration tests. No Galadril edits. |

Use existing named module paths to expose additions. D3 alone edits li-core exports and shared manifests after agreeing on signatures. Put lane-specific proof files under each owned crate. Route dependency and lockfile requests through D3. Each lane can start with independent characterization fixtures and local fakes. Exchange pinned interface commits before linking. Never copy a peer's private implementation.

## Slices and merge order

1. **D3.0 boundary.** Capture the legacy singleton, batch, pooled failure and asynchronous cancellation behavior. Reject cross-issuer collisions, unsupported capabilities and mixed generations before callbacks. Add typed [LI/2](LI-ESKG-v2-Architecture.md) inputs, capability negotiation and a fake fenced host. Export the common types first.
2. **D1.1 provider admission.** Start with duplicate OCR roots, a misordered table axis, duplicate observations, unsupported hard support and an over-budget tensor. Extend the existing FactorProvider path with scoped two-phase sizing and emission. Require complete lineage before solving. Preserve the single-provider fast path under equivalent checks.
3. **D2.1 replay and allocation.** Reproduce the reverted maximum effect ID on restart and the evidence-only retry. Add the [L/2](LI-ESKG-v2-Ledger.md) operation marker, all-time issuance, immutable records and conditional writer. Test equal and conflicting retries, expired writers and invalid input after decode.
4. **D3.1 bounded execution.** Saturate pending queues and leave one result stream unread. Require an unrelated reserved tenant to progress and a sealed batch to retain its exact membership. Implement credit transfer, cancellation supervision, scoped pools and stable result routing. Follow with the same tests through Python.
5. **D1.2 inference.** Differentially check the existing solver against tiny enumeration. Isolate a tree from a disconnected cycle. Add component scheduling, coherent shared births, typed uncertain relations, constrained actions and marginal-only refusal. Include multimodal swaps, late observations and counterexamples from [inference](LI-ESKG-v2-Inference.md).
6. **D2.2 corrections.** Reject a triangle split with an alternate path and an incomplete plan omitting a post-merge observation. Implement old/new reverse closure, interval precedence, complete allocations and invalidation. Verify historical cuts, dependency alternatives and superseded intents against independent replay.
7. **D2.3 durability.** Inject failure before and after each sync, checkpoint installation, host commit and receipt append. Implement streaming recovery, versioned import and fenced reconciliation. Demonstrate safe refusal for a missing trusted head, incompatible reader and ambiguous non-idempotent effect.
8. **D3.2 composition.** Join D1.1, D1.2 and D2.1–3 through ports. Verify coupled batch output, one allocation per common birth, stable status after a lost response and no publication after a racing revocation. Test denied bridges through raw admission and narrower same-tenant reopen. Keep legacy Vision unchanged.
9. **D3.3 optimization.** Introduce authorized candidate indexes and component reuse separately. Pair each with exhaustive and cold references and the [qualification matrix](LI-ESKG-v2-Performance.md). Revert a failed optimization independently. Hand off a versioned binding and compatibility fixtures to the later Vision team only after all required gates pass.

## Acceptance evidence

* Preserve `crates/li-runtime/tests/{dynamic_identity_e2e,v2_invariants}.rs`, solver tree tests, storage conflict and failure tests, workspace and scheduler tests. Run `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test --all-features --locked`, `uvx --with pytest pyright python`, `uv sync --frozen --directory python` and `uv run --directory python pytest` as applicable to the pinned CI environment. Keep CodSpeed build and run comparisons separate from correctness gates.
* Add seeded property suites for axis permutations, support, partition feasibility, revision transitions and reservation conservation. Fuzz framed lengths and codecs, root DAGs and callback outputs. Mutate overlap checks, receipt dependencies, writer epochs, selector invalidation, high-water marks and credit release. Require a failing witness for each removed control. Report surviving mutants and limitations.
* Establish a pinned Verus harness before claiming proof. Target bounded checked table offsets and unique ownership of consumed roots in D1, monotone issuance, split coverage and replay induction in D2, and credit conservation plus no release on an invalid gate in D3. Record trusted assumptions and refinement to executable code. Floating-point calibration, filesystem durability and live host ordering require independent evidence.
* Require independent architecture, security and proof/performance reviews. Archive exact revisions, commands, corpus and artifact provenance, thresholds, failures, benchmark distributions and rollback drill. Keep autonomous LI checks in Cargo and uv. Later Galadril Bazel builds and tests require BuildBuddy. Autonomous GOL validation remains in its GitHub Actions workflow.
* Block capability advertisement on absent versioned fixtures, unresolved authority ordering, unsupported protected storage, unverified host deduplication, missing representative data or unmet quality and resource targets for that capability. Keep shared durable paths disabled until qualified. A local fixture cannot qualify a distributed release.

## Cross-review record

The independent technical and scientific drafts were compared against Scientific interfaces and admission draft 2. The [identity](LI-ESKG-v2-Identity.md) and ledger split rules now defer the entire correction if an allocation is undecided. An applied split requires complete membership and explicit retain or reassign decisions. The following agreements are regression gates.

| Owner | Witness | Required behavior |
| --- | --- | --- |
| D1 | Two Outside outcomes and two equal unary marginals in a bijection | Neither supplies a complete partition. Reject a complete export lacking coherent assignments. |
| D1 | Odd cycle with pairwise inequalities | Use exact support checking or refuse. A local fixed point cannot certify feasibility. Preserve the [three coupling weights](LI-ESKG-v2-Theory.md) in the separate study harness. |
| D2 | Replace [1,5) by [7,9), then reopen with less authority | Select the recorded head first. Deny unauthorized prior outcomes on equal retry. Compare custody to operation replay separately from fresh refitting. |
| D3 | Two installations reuse key 7, or the same bytes request a weaker definition profile | Preserve both occurrences and reject a downgrade against the independent trusted minimum. |
| D3 | Foreign queue full, hidden bridge added, same permitted raw history | Keep admission and every visible field invariant. Private epochs and internal denials cannot change the comparison premise. |

Only logical justifications admit OR across support groups. An omitted candidate or rejected alternative can still influence inference and obligations. Keep each such dependency through correction and publication. The remaining cross-owner blockers are the authenticated cut, host fence and deduplication contract, plus signed compatibility fixtures and measured qualification. This review concerns specifications only.
