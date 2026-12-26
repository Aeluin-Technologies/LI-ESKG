# Evidence-directed cohort experiment

The [six-row study](partitions.md) exposed two failure modes. Neighbors
by name exclude true links and a uniform partition prior with neutral
missing edges encourages spurious ties. Keep the [original
output](../../docs/v2/evidence/partitions-v1.jsonl). This second experiment
changes scheduling **and** scoring together. It cannot attribute a change
to either alone.

Reproduce with the remote `//:cohorts` target. Freeze the same SN and
synthetic panels, the [Restaurant sample](retrieval_v3.md), and a new draw
of the independent two-record generator with seed 295081. Only that last
draw was unseen in retrieval experiments. Fit nothing to its outcomes.
Never pool panels. Use the same class and pair metrics as the first study.

1. Retrieve the entire panel using the v3 name schema and real Splink.
   On this union only, rank edges by Dice on trigrams of token-sorted
   names, plus 0.30 for a shared nonempty code and 0.20 per shared
   contextual key. The rank has no probability interpretation.
2. In descending rank down to 0.55, tie breaking by input position,
   co-schedule endpoints when their combined cohort would have at most
   five records. This only allocates work. No equality is asserted.
   Count untouched observations as predicted singletons. Include all
   cross-cohort errors in global metrics and report their positive count.
3. For each nontrivial cohort use the native proposal path with token-sorted
   names. Use fixed illustrative exact (0.55, 0.0005) and near (0.35, 0.005)
   match and nonmatch masses and the original code masses. Disable TF in
   this second score because small selected cohorts distort frequencies.
   Add 0.75 nat per block. Keep the single shared log pool. Score every
   possible local pair from the joint law. Select no identity for delivery.
   Aggregate risk and latency over nontrivial calls only. Risk measures a
   wrong partition **within** a call, conditional on its maximum mass.
   End-to-end elapsed time includes scheduling and retrieval, excluding
   downloads and final cluster scoring.
4. Report raw log loss including infinite values. Additionally probe a
   separate coherent sensitivity law. With probability 0.95 use the
   product of the exact cohort laws with disjoint labels. Otherwise assign
   every record independently to one of n uniformly chosen latent names.
   Thus the alternative marginal is 0.95 p + 0.05/n on every pair. This
   deliberately hypothetical contamination rate is neither estimated
   calibration nor a repair to the primary benchmark. It never changes
   the emitted hypotheses, retained support, MAP diagnostic or policy.

These procedures are restricted to public and generated study inputs.
A global scheduler in a host would require a single authorized view of
all inputs and its own dependency and revocation boundary. The private
bridge only takes one independently admitted question at a time.
