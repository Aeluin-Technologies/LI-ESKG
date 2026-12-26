# Closed cohorts and uncertain partitions

Use [the sparse search](src/partitions.rs) when every observation has one
latent referent inside a closed, approved cohort. The caller must pin the
ordered input, factor order, provider and calibration revisions, candidate
selection, dependencies, constraints, numerical profile and search policy.
An unobserved pair has zero energy. Cutting a cohort at a missing candidate
edge would impose a hard separation, which requires independent support.
A change to cohort membership can change even distant pair probabilities.
Refreshing disconnected pieces is justified only under explicit separation
and a prior that factors over those pieces.

Use [the finite model](src/finite.rs) for admitted existing identities, noise,
outside allocation, relation variables, dense n-ary tables and exact
component reuse. Its masked Cartesian enumeration provides a differential
oracle for small cohorts. [Sum-Product](src/solver.rs) remains the marginal
solver. Exact tree marginals and converged cyclic estimates do not determine
a unique joint law. A cyclic fixed point can have biased marginal estimates.
None of these solvers allocates an identity or authorizes a merge.

## Probability law

Represent a partition by its restricted growth string. Start with label 0.
At each step choose an existing label or the next unused integer. This gives
one representation per unlabeled partition by order of first appearance.
Equality is transitive in every row. The same label in two rows need not
refer to the same entity.

For a feasible partition π the unnormalized log weight in nats is

```text
s(π) = b |π| + Σ eᵢⱼ 1[i ~π j] + Σ gₖ 1[π restricted to axesₖ matches patternₖ]
P(π) = exp(s(π)) / Σ_{feasible ρ} exp(s(ρ))
```

Here b weights each latent block. Zero gives equal prior weight to every
partition, so three observations without evidence have five alternatives of
mass 1/5 each and each pair has probability 2/5. The host must select the
prior for the cohort. Different cohort sizes generally induce different
pair priors. Hard equality, inequality and forbidden patterns remove rows.
Soft coefficients are conditional model energies. The application handles
shared information and removes any prior already present in provider odds.
Treating a Gibbs distribution as empirically calibrated requires validation
on the selected population.

Each term closes once when its last coordinate is present. For a temporal
rule the application puts the observation indices in valid-time order.
For example axes (2, 0, 1) with local labels (0, 1, 0) match the global
assignment (0, 1, 1). A correction to valid time can change the order,
the term and its provenance. Recompute the affected cohort under a new
generation. A pattern compares equality structure, never numeric label IDs.

## Numerical admission

Exact means exhaustive support under a bounded binary64 computation.
Before either search, let A be the sum of absolute pair and pattern
energies plus n times the absolute block coefficient. Include every soft
term, even when constraints make it inactive. Let D be n + 1 plus the
largest number of soft pair and pattern terms in any one layer. Each
coefficient passes through at most D additions along a path from its layer
through prefix extension and subtraction of the maximum score. The latter
operation involves two worlds, with total absolute input at most 2A.

With round-to-nearest binary64 and unit roundoff u = 2⁻⁵³, the absolute
accumulation error in any centered log weight is bounded by
2A D u / (1 − D u). Here D ≤ 4,608, so 2A D × 2⁻⁵² is a conservative
upper bound. Addition or subtraction of binary64 operands with a
subnormal result is exact under gradual underflow. Round A and the final
bound upward. Reject with `SolveError::Numeric` above 1e-10 nat. This
deliberately rejects some safe cancellations. In particular a common
two-block weight of 2 × 10¹⁷ could erase an additional ln(3) and make a
3:1 choice appear tied. No automatic coefficient clipping or prior change
is permitted. Re-admit any reformulated model under a new generation.

The bound applies to the supplied binary64 coefficients. It excludes
estimation error, input conversion, exponentiation and normalization.
Unrepresentable retained probabilities still fail separately.

## Bounded approximation

Exact search keeps every admissible prefix. A beam retains at most W at
each depth by accumulated score, breaking ties lexicographically. Future
factors can reverse this order. A retained world is not guaranteed to be
the global optimum. Pin the observation order for reproducible pruning.

All probabilities use the retained joint law. For each depth d with
discarded prefixes, let m be their count and u their largest log score.
These discarded subtrees are disjoint across all depths. For a later
observation i (one-based), at most i choices exist. Let cᵢ be the sum of
positive contributions closing there, including any positive block weight.
Then an upper bound on the number of omitted completions at that depth
is 2^k where

```text
k = ceil(log₂ m) + Σ_{i>d} ceil(log₂ i).
```

A completion has score at most U = u + Σ cᵢ. The implementation uses the
same layer and term order for the positive envelope, preserving monotonicity
under finite machine addition. If h is the best retained score, the
normalizer is at least exp(h). For h ≥ U the omitted probability from this
depth is at most 2^k exp(U − h), hence at most 2^(k − floor(h − U)).
Use 1 for an uninformative bound, round the gap downward and round sums
upward. Cap the total at 1. This loose dyadic bound avoids exponential
underflow. It concerns pruning under the computed energy model, excluding
normalization roundoff, candidate loss, calibration and specification error.

The total variation distance between a law and its restriction normalized
on retained support is exactly the missing mass. Consequently the bound
also applies to any pair or joint event. A retained mass q and bound ε
imply an event probability in [(1−ε)q, (1−ε)q+ε]. Derive threshold actions
only if the application can safely use that interval. An unconverged beam
can return q=1 with ε=1, which provides no evidence of certainty.

| Status | Meaning |
| --- | --- |
| Exact | No pruning |
| ApproximateConverged | Pruning occurred and the mass bound meets tolerance |
| ApproximateUnconverged | Pruning occurred and the bound exceeds tolerance |
| Truncated | Work or frontier limit reached, no distribution |
| Abstained | Every retained path died after pruning, no distribution |

Only exhaustive exclusion proves infeasibility. Loss of authority cancels
the search. No partial prefix can be emitted. The host must fence release
and recheck permissions before publication.

## Cost and verification

The profile admits 1–256 observations, distinct unordered pairs per list,
and up to 4,096 patterns of arity 2–16. Width cannot exceed the smaller of
65,536 and floor(1,048,576 / n). Expansion keeps one prior frontier and
at most two widths of candidate rows before selection. Each attempted
extension at depth d costs d units, plus one per closing pair or link and
the sum of squared closing pattern arities. Normalization and all pair
projections cost 1 + n(n−1)/2 units per retained partition. These counters
exclude bounded validation, selection, sorting, allocator and host costs.
They do not estimate elapsed time.

For eight unconstrained births the dense oracle charges 8 × 8! = 322,560
units. The sparse search charges Σ d Bell(d) = 40,817 extension units and
29 × 4,140 = 120,060 projection units. Both represent 4,140 alternatives.
[Dense differential tests](tests/finite.rs) check this calculation, sixteen
weighted cohorts and the 52-world roundoff regression. [Search tests](tests/partitions.rs)
compare retained support and every pair against exhaustive inference at
four widths on forty deterministic six-observation models. They also cover
hard contradictions, out-of-order temporal terms, work exhaustion, loss of
support after pruning, cancellation and a broad 256-observation cohort.
These are algorithm checks. Scientific accuracy and latency require
separate matched-population measurements.
