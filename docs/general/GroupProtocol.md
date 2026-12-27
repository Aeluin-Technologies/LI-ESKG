# Supplement G1 — field-restricted group moves

Pre-register on 49dd460. Retain the entire [L1 law and estimands](LiteralProtocol.md).
This is a descriptive replay of seen panels. The only intervention is a change
of transition kernel. No target fitting, promotion, decision or publication.
No change to the five prior methods or the historical L1 route.

## A conditional update on set partitions

Fix a present field f and an observed literal x. Let S be all rows with x
in f. Hold fixed the restriction of the partition to S (the equivalence
classes induced on S). For each such class A of size 2 through 6, temporarily
remove A. Conditional on the remaining partition and the restriction to S,
the alternatives are every occupied block with **no** member of S, and
exactly one new block. In particular the previous placement remains legal.
A destination containing another class of S would merge distinct classes
and break this conditioning. A sole class may leave an empty complement.
Skip singletons and larger classes as identity kernels. These skip criteria
depend only on the frozen restriction. They bound the cost and log odds of
one update. Missing reports define no group, empty strings are present.

For a destination of size l and s=|A| let k count occupied blocks after
removal. For fixed M-EP with lambda one, discount zero and roster n,
the prior multiplier is (l) rising s for l>0 and n times (s-1)! for a
birth. Keep n fixed. For each of the two fields, if the destination has
m observed values and counts c_v, and A contributes r observed values
with counts a_v, multiply by

    product_v (q(v) + c_v) rising a_v / (1 + m) rising r.

For a birth use zero counts. Factors independent of destination can be
dropped. Evaluate in logs and reject numerical loss. Draw once from the
normalized mass. Conditional on S's restriction and the other rows this
is a heat bath, so preserves the conditional distribution, hence also the
unrestricted target. The order of classes must depend only on that
restriction, e.g. by smallest row index. The order of literals must
be independent of the current partition. This argument is for unlabeled
blocks. Do not count distinct vacant slots or infer identity from labels.
A sweep of invariant kernels need not be reversible. The subsequent ordinary
full sweep retains connectivity in exact arithmetic. Neither this argument
nor a small empirical gap guarantees finite-run precision with a 53-bit grid.

## Matched comparison

Run two explicit schedules under the private study interface only. Reject
other laws, priors, unsupported methods, unknown schedule names, invalid
inputs and resource excess. Poll cancellation throughout. Preserve the
ordinary unscheduled response. Bound by 864 rows and the existing L1 limits.
Use sparse counters, no candidate restrictions and no quadratic storage
inside the kernel. Precharge both schedules for two passes and extra scratch.

* GG performs two ordinary collapsed sweeps per iteration.
* FG first updates all eligible groups in one field, alternating field zero
  and field one from iteration zero of each chain, then performs one ordinary
  collapsed sweep. Use ascending first occurrence for literals and classes.

Use the same initial partitions in each arm, disjoint deterministic streams
per chain within an arm, and the same chain seed in the two arms. Freeze seed
20261228. Four chains, 128 warmup iterations and 256 retained iterations each.
Same upper bound of two passes over the rows. FG can skip work and a group
draw costs more per destination. Measure actual time, CPU, peak RSS, I/O,
group sizes, eligible updates and changes of unlabeled placement. Neither
theoretical work nor event counts are an efficiency comparison by themselves.

Only the second pass (ordinary in both arms) contributes a world and both endpoint
conditional estimates, exactly once. Use all six L1 test frames, projections,
queries and fixed monitors. Report both existing diagnostic screens and
the maximum conditional gap over **all** queries, plus count over 0.10.
Keep 1.01, ESS 400, MCSE 0.01/0.025 and gap 0.10 cutoffs, including
constant/undefined vetoes. Record empirical and conditional proper scores,
calibration, paired entity bootstrap differences conditional on fits and
simulation. Never rank the target on the basis of failed chains.
No extra search over field order, caps, priors, seeds or schedules.

Before public runs verify every legal destination and the reverse flow
for each eligible conditional class on exhaustive tiny partitions against
direct independent masses to absolute error below 1e-10. Include occupied
and empty complements, competing groups, mixed missingness, repeated and
novel values, and the cap. Test against the L1 exact oracle on a moderate
fixture, monitor replay, cancellation, budget and private-wire refusals.
Preserve failed tests and scientific outcomes in the account of the study.

## Binding clarifications

Accept the [mathematical](MathGroup.md) and [boundary](SecurityGroup.md)
conditions. Assign each chain an interval of 2^32 SplitMix64 steps,
starting from the seed advanced by that interval times the chain index.
At most 864 initial shuffling calls and 4 × 864 calls per iteration over
at most 5120 iterations fit each interval. L1 has one scenario and no
trajectory draws. Restore the canonical row order before each initial
shuffle. Match starts across arms. Use the private ceiling of 10^12 work
units for both arms. Freeze class membership by row and count an isolated
group returning to an empty slot as unchanged. Use both alternating phases
equally. Pooled diagnostics for the two-phase schedule are exploratory.
Withhold nonfinite contrasts. Measure peak RSS and I/O of the complete
worker separately from per-arm solver timings. No claim about the order
of wall costs from single runs.
