# K4 · Continuous recovery from verified pairs

Prospective synthetic reference after b09df72. The [K3 grid](SourceResolutionResults.md)
overcovers in every stratum. Can a continuous distribution recover
calibrated uncertainty when the direction is identifiable? Does this
improve prediction? Retain the K3 known Q=(1,3,2,2)/8 on four cells
with coarse groups {0,1},{2,3}, c=1/2, exogenous sources, no masks,
true same-entity groups of size two, and mandatory abstention. Each
group consists of two reports from the same source. Keep all K3
criteria. No cross-only recovery, unknown Q, unverified training,
real panels, Rust solver expansion, model selection or production.

## Hold the first two moments fixed

Draw H uniformly from {0,1}. Given H, draw the rates independently.
For H=0 the K3 rate is .25 with probability .75 or .75 otherwise.
For K4 use Beta(3/2,5/2). Reflect both distributions about .5 for H=1.
Both have conditional mean 3/8 when H=0 and variance 3/64 in either
state. Hence marginal mean 1/2, variance 1/16 and between-source
covariance 1/64 coincide. The sources share H even when labels are
given. Higher moments and support change together.

Let q be the row law and B the channel that averages a conditional
coarse redraw and an unrestricted redraw equally. The observation
kernel is K_f=fI+(1−f)B. For rows x,y from one verified entity,
source indices s,t, use

    J_st(x,y) = sum_k q_k K_fs(k,x) K_ft(k,y).

Equivalently divide by q_x q_y to obtain
`1+E[g_s g_t](A−1)+E[f_s f_t](F−A)` after integration, using K3
projections and g=(1+f)/2. Within each source the positive square
root of the fine coefficient identifies f on [0,1] because both
projections have nonzero centered increments. The two priors give
identical single-pair predictions before training for all source
combinations. Contrast only the prior distributions at fixed training
reports, truth, prediction experiment and exact target likelihood.

## Estimation, before scoring

Given m pairs per source, pass only two ordered 4×4 count tables to
each fit. No latent indices, true rates, test labels or validation
scores. Conditional on H integrate each source separately. Weight H
by both training evidences and then mix. Return means, second moments,
cross moment and marginal uncertainty. Preserve the dependence
through H for the cross prediction. Compare with direct K3 summation
over the four ordered cells weighted (5,3,3,5)/16. Include the
complete per-report reference masses in log evidence, without
multinomial coefficients. All scoring integrates parameter uncertainty.

Use SciPy positive Gauss–Jacobi quadrature with the Beta weight. Each
source likelihood is a product of m quadratics. At m+2 nodes the
full integrals through degree 2m+2 are exact in exact arithmetic.
Evaluate likelihoods at interior nodes by summing counts times log
probabilities and combining with logsumexp. Recompute at m+32 nodes.
For a CDF evaluation at t, integrate [0,t] using f=tu, absorbing
u^(a−1) in the Jacobi measure. The remaining weight is
t^a (1−tu)^(b−1) / Beta(a,b). For the upper tail use f=1−(1−t)u
and exchange a,b. These split integrals are numerical approximations.
Use m+32 and m+64 nodes. Compute both tails directly. Evaluate
coverage only after the fit, without updating means or predictions
from the scoring argument. Check both orders, finite log evidences,
support, positive masses, complement and normalized sums. Require
absolute differences below 1e−10 in full log evidence, moments and
tail probabilities. Refuse ambiguous coverage within 1e−10 of a
cutoff or any failed check. Count lost contributions and do not infer
a global error bound from these checks.

Independently verify using a positive polynomial expansion for small
fixtures. Each pair mass has coefficients Bᵀdiag(q)B,
Bᵀdiag(q)+diag(q)B and diag(q) in the basis (1−f)^2, f(1−f), f².
Convolve and integrate term k with Beta(a+k,b+2m−k)/Beta(a,b),
using both incomplete beta tails. Check every possible ordered pair
from each source at m=1, no data, and deterministic examples at
m=2,4,16,128,512 with distinct or equal records. Check the discrete
reference and both continuous orders, source reversal, prior matching,
prediction, invalid input and refusals before launching recovery.

## Fixed evaluation

Use NumPy default_rng seeded [20261231,i], i zero-based in the order
(.25,.25),(.25,.75),(.75,.25),(.75,.75),(.35,.65),(.65,.35),(.5,.5).
For each truth generate 1,000 independent repetitions, drawing a new
latent cell for each pair and two independent reports conditional on
it, once for source 0 and once for source 1. Prefixes m=16,128,512
reuse reports within repetition. Use every repetition. m=128 matches
the largest K3 repeated design. m=512 is a larger synthetic experiment
with 2,048 reports. Recompute both fits on identical samples.

For each of 21 strata and both models report bias and its absolute
value standardized by the sample SD of posterior means (ddof 1),
RMSE, average posterior SD, equal-tail 95% marginal coverage, and
order counts with a 1e−10 mean tolerance. An undefined denominator
withholds recovery. For a continuous rate the true value is included
iff each tail at that value is at least .025. For the grid take the
smallest point reaching .025 or .975 respectively and include both
endpoints, including when truth is off-grid. Mark off-grid grid fits
misspecified regardless of coverage. Check 90–98% per marginal and
median standardized bias below .15 across the two sources. Treat
m=512 as primary and report all smaller strata separately. No partial
pass can establish general recovery.

For source pairs 00,01,11 report mean total variation of the fitted
same-entity table against the generating table and maximum marginal
error against q. For each new independent two-row roster under
M-EP(1,0) use prior match probability 1/3 and unrelated mass q⊗q.
The predicted link probability is J/(J+2q⊗q) with posterior predictive J.
Average Brier and natural log loss over both true states and all 16
outcomes under the **generating** law, then over repetitions. Report
paired differences (continuous minus grid) with Monte Carlo SE across
1,000 training replicates. Include the risk knowing the true rates.
Check probability normalization and nonnegative expected regret
within 1e−10. No multiple-testing claim, calibration transfer, new
partition backend, deployment or authorization follows.

## Scope and reproducibility

Use only pinned scientific Python on Linux BuildBuddy without test
cache. Verify the 8 CPU and 32 GiB guest for recovery. No inputs from
outside fixed synthetic tests. Cap at 1,000 repetitions per stratum,
512 pairs per source and 576 nodes per integral. Keep output under
256 KiB, finite aggregate JSON only with explicit abstention, no
publication or eligibility. Withhold on failed checks. Keep separate
oracle and recovery records, verify their revision and SHA-256, and
preserve earlier gates, records, interfaces and authority boundaries.

## Conditions incorporated before implementation

At revision `6bca5e4`, the text through the preceding section is the
original reviewed proposal including its final newline. The current
rendering quotes the projection formula to prevent Markdown links. The [mathematical](MathContinuous.md)
and [defensive](SecurityContinuous.md) conditions apply in full.
Use exactly the five interior CDF thresholds .25, .35, .50, .65,
.75 on all oracle fixtures. For m=2,4,16,128,512 cycle ordered
outcomes (00,13,22,10,33,23,11,30) and (23,11,01,33,20,11,22,13)
for the two sources. Also check source reversal. At m=1 use all 256
two-table combinations. Validate integer counts and identical m before
conversion. Keep batches at most 1,000 fits and node counts at most
576. Reject inputs exceeding either cap. Never cache training data.
Log coefficients distinguish impossible terms from small positive
contributions. Count underflow in normalized weights, direct incomplete
beta calls on supported terms and quadrature sums. Required final
probabilities and their complements must remain positive. No claim
of error control beyond the recorded checks. Use both conditional
source log evidences for each hyperstate. Preserve the full tails
and reject ambiguity in either order. For the grid use both endpoint
masses directly, centered residuals and scaled sample deviations.
For equal truths report order counts without a preferred direction.
