# Independent defensive implementation review of O1

**No outstanding blocker for the private diagnostic.** Reviewed dd79ca0 through 3b650d50a5e1fe76ee33da29a6b8227541d774d6 against OrbitProtocol.md and its clarifications. I inspected the supplied artifacts without launching builds. All 534 tracked files in the local staging tree matched the reviewed revision.

## Isolation and admission

The fixed worker processes the six named frames sequentially. It checks each L1 artifact against the versioned manifest, verifies roster sizes, universe, entity count, annotation count and complete query coverage, then reconstructs the existing training-only Splink control. Both control losses must agree within strict absolute tolerance 1e-10. The common scorer also computes ancillary diagnostics for the original control. Those diagnostics are discarded. The bounds never enter fitting, calibration, decisions or persistence.

Each train and test roster is bounded at 512 rows, allowing up to 130,816 comparisons in the unblocked control. The scored frame has at most 126,756 distinct ordered upper-triangle pairs. Per-field signatures use the full test roster before query restriction. Typed markers distinguish absence and unique values from repeated literals. Label-dependent cell counts are temporary and bounded by the query count. The worker emits pooled frame statistics only, sanitizes failures and withholds output until every frame completes.

## Evidence and limits

[orbit7a](https://app.buildbuddy.io/invocation/f4048423-a136-4572-a708-895befd87b22) executed and passed general_orbit. Three preliminary tests covered tiny exact posterior marginals in both tails, row permutations, restricted frames, mixed and pure cells, malformed inputs and comparison boundaries. I checked the six frozen file digests and all twelve reported control losses against the staged L1 references. Worker peak RSS was 428,544 KiB on an unverified reference topology.

All 24 point comparisons across six frames, two losses and two margins returned `not_excluded`. None reached the numerical boundary. The relaxation proves no impossibility here and supplies no evidence that the exact target can achieve a gate. In particular, zero floors on Restaurant do not establish perfect prediction. Earlier failures remain in force. The report retains abstention, ineligibility and publication denial.
