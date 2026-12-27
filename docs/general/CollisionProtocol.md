# I2 · Can the original finite v2 posterior meet the loss criteria?

Prospective diagnostic at c2555fd. Retain all [gates](Protocol.md),
all six previously examined full evaluation frames and the original v2
[training and support](../../benchmarks/identity/general/projection.py).
Use M-EP(1,0) at n rows. No sampler, test-driven training, changed support,
new decisions or production path. This question concerns exact **marginal**
scores under this particular generative law.

## Ceiling from collisions of latent trajectories

Use the [I1 identity](IndependentProtocol.md) before any simulation.
Condition on scenario and trajectory allocation of the entire roster.
If rows i and j have different trajectories their link probability is zero.
If they have the same trajectory h, two tables can still draw that value.
Their conditional link probability is 1/(1+θπₛₕ). Conditioning on row
data does not distinguish the tables once these trajectories are known.
Mixture over the common scenario and row allocations therefore gives

    a = min over all scenarios and trajectory indices of θπₛₕ
    P(i ~ j | D) ≤ c = 1/(1+a).

Take θ=n at the existing roster size. Use every positive-mass state
even in tiny-weight scenarios. Use the actual fitted base, including
the prespecified interaction. Do not combine trajectory classes or
replace the base with the frequencies of observations. This upper
bound requires positive finite support and the factorization above.
It does not concern continuous bases, other priors, I1 implementation
limits, a post-calibrated classifier, a different observation model
with explicit extra block information, L1 or the order experiments.

Give a hypothetical oracle the **evaluation** outcome of each query.
It may predict exactly zero on negative pairs and c on positives.
With positive fraction f this yields simultaneous lower bounds

    Brier ≥ f × [a/(1+a)]²
    log-loss ≥ f × log1p(a).

These bounds are optimistic and need no independence between pairs.
They hold also for each fixed-fit nonnegative reweighting with the
original roster and c held fixed. No resampling changes θ or retrains.
For each metric compare the bound against 1.02 and 1.05 times the
frozen Splink loss, by the existing absolute 1e−10 boundary rule.
Exceeding the threshold excludes achieving the point criterion against
this comparator and hence against a better one on that frame. Otherwise
the test is inconclusive. No domain-wide guarantee or multiplicity claim.
Report paired percentile intervals of bound minus threshold using the
original 2000 entity bootstrap resamples, original stream per dataset,
fixed fits, sources and frame, with at least 1900 finite draws. Keep
the point and interval separate. Do not treat empirical frequencies
from a finite number of posterior draws as exact model probabilities.

## Reproduction and safeguards

Use only the original six frozen public v2 controls with a posterior
(Spend, Restaurant, Cora, Abt–Buy, Amazon–Google, DBLP–ACM). Match
their evidence manifest and digests, model selection, training and
held-out denominators, complete published components, ordered query
frame, projection audit including fitted scenario weights, and both
Splink losses to tolerance 1e−10. Use the same source adapters, entity
splits, schema, typed fitting and full-frame Splink control. Preserve
any original source caveats. Only training data and unlabelled rows
enter model fitting. No new comparison on partially listed pairs or
on DBLP–Scholar. Reject malformed, missing or discrepant inputs.
Restrict to the registered control frames, at most 512 rows per fold
and 126756 queries per test frame. Retain no row identities, individual
predictions, local signatures, small cell counts or private trajectories.
Release only aggregate results for these public controls. Bound the
response and sanitize exceptions. No approval or automatic action.

Check through eight observations under both I1 priors against exhaustive
marginals, including missingness, unbalanced base and multiple scenarios,
strict inequality, a one-state equality case and a rare-state negative
control. Verify the losses against direct scoring, bootstrap pairing,
boundary behavior, bad supports, wrong priors and inconsistent controls.
Require absolute numerical discrepancy below 1e−10 for equality checks.
All experiments use pinned Linux BuildBuddy workers without test reuse.
Any unsupported case withholds the comparison. No gate is relaxed.

## Binding review conditions

Apply the [mathematical](MathCollision.md) and [boundary](SecurityCollision.md)
reviews. Pin the original manifest by SHA-256. It stores scenario weights
and projection summaries, without complete trajectory vectors. Confirm
every recomputed fitted mass independently. For H states, r active binary
indicators and β in {0,1}, the normalized weight of state h must be
exp(β I_h)/(H + r expm1(β)). The Gaussian penalty affects only scenario
weights. Require a nonconstant interaction. Use list(DOMAINS).index(task)
from public.py with no offset. Compute separation a/(1+a) directly.
Retain the original eight-resample batches. Splink scratch may include
130,816 temporary deduplication pairs within a single bounded roster.
The six-panel aggregate must fit within 64 KiB. Sanitize warnings and
exceptions. These are replays on previously observed evaluation data.
