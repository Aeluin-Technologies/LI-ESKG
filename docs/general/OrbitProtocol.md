# Supplement O1 — a lower bound before sampling

Study the existing normalized L1 target, with no change to the solver or
to previous experiments. Freeze on dd79ca0. Use the same six already seen
test frames, entity splits, trained prefix bases, masks, queries and L1
two-field Splink control. No MCMC. No new scores will be passed to any
training routine, selection policy, calibration, decision or publication.
This diagnostic uses test truth only to bound attainable test losses.

## Invariance and a relaxation

At fixed roster n with exchangeable M-EP(1,0) prior, the partition-dependent
part of the integrated likelihood for a field in a block is

    product_x product_{j=0}^{c_x-1} (1+j/q(x)) / m!

where m counts present reports and c_x counts value x in that block.
Missing reports contribute nothing. A value present only once globally in
that field contributes a factor one to the numerator in every partition.
This argument uses global test-roster frequencies per field across sources.
It does not depend on training frequency. Only the denominator sees the
presence of a unique report. Keep empty reports distinct from absence.

Give each row two tags, one per field. Each tag is missing, globally
unique, or a repeated literal carrying its exact value. Permuting indices
with the same pair of tags preserves the prior and the centered likelihood
after the same action on the partition. Therefore every pair with the
same unordered pair of row signatures has the same exact marginal. Source
and query membership contribute no likelihood term in L1. Intersect each
orbit with the scored frame, even when a permutation could take a query
outside it. Also measure the weaker literal-only invariance without
coarsening unique values. Both bounds concern exact marginals, not an
arbitrary noisy realization, a different model, or a score using extra data.

For each nonempty orbit intersection with m queries, h positive, the
minimum empirical Brier sum over a constant probability is h(m-h)/m and
the minimum log-loss sum is h log(m/h)+(m-h) log(m/(m-h)), omitting zero
terms. Sum and divide by the number of admissible queries. This relaxation
even allows knowledge of test labels and ignores consistency constraints
across pair probabilities. Do not retain local frequencies, individual
predictions, labels or signatures. Report occupied cells, mixed cells,
mixed queries and mixed positives. For each loss compare its floor with
1.02 and 1.05 times the existing Splink test loss. If the floor exceeds a
bound, that point criterion is impossible for this exact target on this
frame. A lower floor cannot imply feasibility. No confidence guarantee,
generalization claim, domain aggregation or change to the binding gates.

## Checks and boundaries

Measure both losses on the complete fixed query frame only. Do not claim a
population parameter or use the floor as a baseline. Verify finite values,
positive denominators, both outcomes, nesting and permutation invariance.
Use independent exhaustive tiny posteriors to test equality inside each
proposed orbit, including unequal base masses, empty and missing values,
cross-file restrictions and full rosters. Require absolute errors below
1e-10. Check analytic losses on known mixtures and pure cells. Match
the six trained control metrics to the frozen L1 artifacts before drawing
conclusions. Emit only sanitized aggregate evidence from a bounded pinned
BuildBuddy qualification worker. No customer data, runtime changes,
retraining decisions, or inferred identities.

## Binding clarifications

Adopt the [mathematical](MathOrbit.md) and [boundary](SecurityOrbit.md)
conditions. Use log1p for both nonzero terms. At either point margin,
report a boundary case if the absolute difference from the threshold
is at most 1e-10. Verify the frozen L1 file digest, counts and both
control losses before releasing any comparison.
