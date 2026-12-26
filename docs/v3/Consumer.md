# Population hypothesis handoff

The receiving team can exercise this contract without migrating a consumer.
ESKG owns observations and materialized identity history. LI proposes
competing assignments. GOL controls the scientific kind, provenance and
authorized flow. Amarth can condition an investigation on one assignment
at a time. No causal inference may return through this interface. Exclude
its transitive derivatives from extraction, provider calibration, scoring
and identity review.

## Producer sequence

1. Build a [manifest](../../crates/li-storage/src/ledger/population/model.rs)
   for a closed authorized projection. Authenticate the exact purpose,
   private scope, generation, deployed definition, provider and calibration
   snapshots, observations including omissions, historical identities,
   model, seed, budget and permissions. Freeze the population before
   indexes, counts, frequencies, feature extraction or ranking. Decline
   the whole operation on any missing right. A changed grant retires that
   private view. Never filter a previously computed global posterior.
2. Use [draft](../../crates/li-runtime/src/population.rs) with a live lease.
   The owner controls the extractor and checks every closed-manifest
   dependency, including absence and issuer isolation. Supply sorted
   unique upper-triangle scores, one absolute energy per selected pair,
   all selector witnesses and original provider outputs. The independent
   Influence check binds the returned Basis before inference. Queries
   in a journaled solve are the candidate pairs. Raw Python experiments
   on preauthorized data have no production credentials or journal port.
3. Inspect the complete draft and retain the independent approved digest
   outside LI. Commit is a new revision or an exact idempotent retry.
   Each operation has one predecessor on its question. A changed family,
   provider, score, roster or event correction requires a new operation.
   An identical retry checks the frozen manifest, historical approval,
   extraction and influence rights without invoking a new provider.
   Assignment or deferral changes alone can reuse the previous draws
   following exact model, generation, time, order, energy and evidence
   checks. Recompute the entire law when those inputs change, even for
   an EP prior. Rebuild frequencies for a changed population.
4. Choose event time and knowledge version explicitly. Intervals include
   the start and exclude the end. The latest transaction covering that
   time at or below the requested version wins. Earlier operations,
   including the original identity anchors, stay readable under their own
   live grants. Never fall back to older data on denial.
5. Call [Journal::export](../../crates/li-storage/src/ledger/population.rs)
   only inside the trusted owner. Its callback retains the transfer grant.
   Serialize the complete `li/population/v1` exchange with the pinned
   postcard codec. A borrowed private record, a saved digest or a
   previously successful read alone never conveys permission.

## Scientific read and release

The [reader](../../crates/li-storage/src/ledger/population/handoff.rs)
requires a separate, authenticated descriptor. The origin and consumer
must agree on the profile, exact revision, independently approved event
digest and ordered blocks. The reader constructs `Archive::seal` from its
trusted reviewed cut. Never trust a descriptor derived only from offered
bytes. Reject unsupported wire revisions. Keep v1 proposal blocks separate.

| Contract member | Meaning |
| --- | --- |
| Scientific kind | `IdentityHypothesis` at both ends, under a restricted flow and the li.read obligation |
| Transport | `li/population-blocks/v1` in the ProposalBlocks shape, 64 KiB data blocks, at most 513 ordered digests |
| Transaction | Independent operation and predecessor pins, knowledge version and valid interval |
| Assignments | World-local canonical labels in observation order. Label equality across draws has no meaning |
| Probability | Equal empirical mass 1/D per draw, including duplicates. A world seen r times has mass r/D in the empirical measure |
| Uncertainty | Budget, seed, unnormalized log target scores, queried conditional probabilities and complementary tails, maximum interchain gap. Mixing and omitted mass are uncertified |
| Dependencies | Complete roster, scoped definition and generation, model reference, authorities bound by scope, provider versions, raw scores, selector provenance, evidence and calibration limits |

The [executable fixture](../../qualification/gol/tests/support/science.rs)
reconstructs the authorized bytes independently. GOL verifies both read
and release. Reject a missing, substituted, reordered or extra block, a
changed revision, down-classification or any revoked right. Deliver the
verified object only after release succeeds. Cancel on timeout and discard
partial results. The owner fences the entire action through its return.
The 32 MiB event budget and the 65,536-byte GOL nominal manifest budget
apply separately.

Read `Hypotheses::draws()` for joint alternatives and
`Hypotheses::proposal()` for diagnostics, evidence and time. Evaluate a
conditional result per complete draw and preserve the input mass. Share
computation for equal worlds only when multiplicities survive. Never
multiply pair marginals to synthesize a joint distribution, normalize
log targets on visited states, collapse the first maximum, pool families
or renormalize away draws which failed downstream. Report any such lost
coverage and withhold the integrated conclusion.

Use `lineage` for one world at a time. A prior identity spanning multiple
blocks suggests a split. Multiple identities in one block suggest a merge.
An unassigned occurrence in an anchored block suggests attachment. Otherwise
a block proposes a birth, possibly containing duplicate rows. Deferred
occurrences, including suspected noise, remain in the scientific law and
receive no suggested assignment. Noise is an explicit deferral designation,
not an inferred contamination process. Host IDs are never rewritten.

## Integration boundary

The fixture uses the existing GOL ScientificRead and Cedar evaluators in
a synthetic authority. Before real use the consumer owner must provision
the authenticated deployment, closed roots, role and purpose, snapshot
and review store, serialize revocation through release and run both
consumer revisions against that authority. No changes were made to Amarth,
Galadril or GOL source trees. Existing Amarth anchors remain byte-pinned.
No consumer deployment, causal feedback or write authority is implied.
