# Generative evidence and posterior reliability

**Research result.** A stable sampler can still give poor identity decisions.
With one frozen categorical channel and M-EP, 14 of 25 longer fits pass
the exploratory checks. None of the 25 shorter fits do. In particular,
on Restaurant all four retained symmetric Binder proposals recover 32
links and suggest 43 false links. Do not select a production model from
these experiments. The default profile still has no implicit prior.

Read the [mathematical contract](Design.md) and the [prior population
report](../v3/Qualification.md) separately. The [new Rust likelihood](../../crates/li-core/src/likelihood.rs)
is normalized over encoded observations conditional on the sources and
mask. Changing the alphabet or noise model changes the data model.
The [new kernels](../../crates/li-inference/src/population/latent.rs)
have no approval or publication path. No Amarth or Splink output changes.

## Observation process

The [projection](../../benchmarks/identity/latent.py) freezes name, code
and the first two context positions, with fixed alphabet sizes 4096,
128, 1024 and 64 respectively. Map a nonempty value to the first eight
SHA-256 bytes interpreted as an unsigned big-endian integer modulo the
alphabet size. A collision counts as agreement. Keep fields represented
on the development side. No fuzzy score is added. No single row contributes
multiple transformations of its name. Address and postal fields can still
be strongly dependent. A uniform redraw and uniform latent frequencies
are deliberately simple, falsifiable assumptions.

Reuse the entity-disjoint Spend Network and Restaurant splits and data
attribution in the [v3 report](../v3/Qualification.md). Generate independent
noisy pairs (129893 training, 314857 evaluation) and triples (21419 and
238471). Treat each of these projections as one pooled source, since the
existing Row projection has no per-row source attribute. Model the
training rate r of links by fixing d=0.5 and rounding
(0.5/r−1)/n_train to millionths for λ. Always use θ=λ n_eval at inference.
For each channel let a=(h+1)/(m+2) with h agreements in m training links
observed at both endpoints. Estimate the copy rate by
sqrt(max(0,(a−1/K)/(1−1/K))). Clip the redraw probability to [.05,.95]
and use .95 when m=0. Pair dependence remains a limitation of this
moment estimator. Propagation of parameter uncertainty is out of scope.

The known-channel control draws a partition directly from M-EP with
λ=.25, d=.5, n=192 and seed 482017, then samples two sources, latent
categories and noisy measurements with 8% independent missingness. Its
parameters are given to the solver. Its prevalence baseline uses the
exact prior link rate. It is a positive control on a single simulation,
not an independent estimate of real deployment accuracy.

## Why the likelihood still fails

The [model check](../../benchmarks/identity/channel_audit.py) uses gold
labels after fitting. Count pairs of distinct entities that agree in at
least two observed fields. Compare with the expectation at fixed masks
under the generative law. Then hold the *observed* nonlink agreement
counts by field and common-field mask fixed and permute the agreement
indicators independently within each mask. The third column is that
permutation expectation, evaluated analytically. It is a descriptive
use of evaluation labels. It never feeds the posterior.

| Population | Uniform model | Empirical rates, independent fields | Observed |
| --- | ---: | ---: | ---: |
| Spend Network | 18.86 | 29.31 | 60 |
| Restaurant | 2.45 | 28.76 | 39 |
| Noisy pairs | 3.03 | 39.28 | 37 |
| Noisy triples | 2.97 | 48.81 | 46 |
| Known channel | 97.36 | 114.03 | 88 |

On Restaurant much of the discrepancy is associated with marginal
frequencies. On Spend Network a large discrepancy remains after replacing
the marginals. Co-occurrence, source mixture and omitted heterogeneity
need further study. These counts do not identify a causal mechanism.

To examine shared endpoints, take two nonlinks A–B and A–C with three
different true entities. On each field count such unordered neighbor
pairs where both edges agree. Uniformly scattering m agreements across
M eligible edges would give each eligible neighbor pair probability
m(m−1)/(M(M−1)). In the last Spend Network context field there are
47,889 such agreements versus about 34,593 under random placement.
This is a graph concentration diagnostic. It does not imply a
significance level, pair independence or a valid replacement likelihood.
See [all five audits](evidence/channels.jsonl).

## Matched posterior comparison

All methods share the same fields, observation order, budgets, sources,
partition parameters and seed within a schedule. Four dispersed chains
begin with groups of width 1 through 4 in random order. The short study
uses 128 warmup and 256 saved sweeps per chain, seed 715103. The longer
one uses 256 and 1024 respectively, seed 631483. Changing both seed and
schedule precludes attributing changes exclusively to chain length.
One split or merge is proposed per sweep in the last two kernels.
The same admission limit and sweep counts do not imply equal CPU time.
Seconds in the [records](evidence/chains.jsonl) cover the extension call,
including encoding the returned sample, before Python result parsing.

The [independent four-row oracle](../../crates/li-inference/tests/latent.rs)
sums latent categories directly under DP with θ=1 and two sources.
For every method compare the scores of visited worlds, total variation
over all 15 worlds (tolerance .09) and all six marginals (tolerance .045).
This checks a fixed simulation against a small reference. It is not a
general convergence proof.

Inspect scalar traces for number of entities, largest block and log
target. Check both orientations of each conditional probability and
the between-chain range of empirical membership frequencies on **all**
pairs. Monitor the union of the 12 conditional estimates closest to .5
and the 12 largest empirical ranges. This localized screen is selected
without labels, but is data dependent and can miss other slow modes.
Use [ArviZ 0.22.0](https://python.arviz.org/en/v0.22.0/api/generated/arviz.rhat.html)
rank-normalized folded split R-hat <1.01, bulk and tail ESS ≥400,
mean MCSE ≤.025 for monitored membership indicators, and both maximum
ranges ≤.10. Reject constant traces and undefined diagnostics. For
binary traces the quantiles can coincide with endpoints and tail ESS
can be uninformative. A pass cannot certify rare-event accuracy.
Use a fixed stride of 4 or 16 to select 256 draws for the existing
bounded decision search. The probability study uses every saved sweep.
Require a unique empirical action and risk below .20 as before. All
MAP decisions abstain. No decision label below confers write authority.

| Evaluation roster | n | True links | Passing kernels out of five, long | Prior or training-rate log loss | Guided log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spend Network | 504 | 88 | 5 | .005911 | .003930 |
| Restaurant | 504 | 43 | 4 | .003054 | .001341 |
| Noisy pairs | 360 | 180 | 0 | .019170 | .015881 |
| Noisy triples | 360 | 360 | 0 | .034470 | .025900 |
| Known channel | 192 | 187 | 5 | .056912 | .020368 |

The auxiliary kernel fails on Restaurant. On both noisy stress panels
all actions are withheld. The guided log losses there are diagnostic
only. A sampler passing a screen has no special status as a better model.
On Spend Network the guided Brier score is .000509 and step AP is .480.
The log-loss difference from the baseline is −.001981 with 95% paired
entity bootstrap interval [−.003427,−.000410]. Use 500 resamples with
predictions fixed and the [v3 weighting convention](../v3/Qualification.md).
The intervals omit fitting, sampler and model-selection uncertainty.
Historical public panels have been inspected before.

### Spend Network at 4096 draws

| Transition | Conditional gap | Empirical gap | Log loss | Symmetric Binder TP / FP | Asymmetric TP / FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auxiliary Gibbs | .08067 | .09766 | .004038 | 40 / 25 | 40 / 2 |
| First field collapsed | .06152 | .07031 | .003945 | 40 / 23 | 40 / 2 |
| All fields collapsed | .07304 | .08203 | .003944 | 40 / 32 | 40 / 2 |
| Uniform split–merge | .03897 | .07422 | .003932 | 40 / 35 | 40 / 2 |
| Guided split–merge | .04068 | .06738 | .003930 | 40 / 24 | 40 / 2 |

The existing 4:1 false-merge penalty yields 95.24% precision, 45.45%
recall and 61.54% F1 on this sample. Agreement on counts does not
establish identical partitions. Under this same penalty the four
retained Restaurant actions still have 17 or 18 false links. Do not
transfer a loss choice between applications without specifying costs.

## Probabilistic proposals and blocking

For guided moves, sample an anchor uniformly. With probability .8
choose a field uniformly and then another row uniformly from those
agreeing on that observed value. Missing values or empty neighborhoods
fall back to the full population. Use the full population directly
with probability .2. Thus each unordered pair has anchor probability
at least .2/choose(n,2), and the ordered-anchor law cancels in the
Metropolis ratio. The proposal uncertainty is integrated by random
transitions. No missing edge is used as an identity exclusion.

On Spend Network a hard requirement of at least one exact category
agreement would exclude 38/88 true links. This is a hypothetical cut on
the new categories, unrelated to the v3 Splink candidate recall. The
guided probability of selecting a true anchor pair is .04026 versus
.000694 under uniform anchors. In 5,120 proposals including warmup,
the guided kernel accepts 55 splits and 57 merges versus zero splits
and three merges for the uniform control. A larger number of accepted
moves does not alone imply higher ESS. This study implements neither
the d-blink software nor its distributed blocking model.

## Variational comparator

The [standalone VI/SVI study](../../benchmarks/identity/variational.py)
uses M-EP's ordered sticks V_j ~ Beta(1−d, θ+jd), j starting at 1.
Keep the first K assignment labels in q with K=n or 2n. Even the last
stick is random. The remaining sticks retain their prior. Fit independent
Beta factors, categorical latent fields and per-row assignments. Update
Beta shapes by expected counts and suffix counts. Update latent logits by
responsibility-weighted copy contrasts. Local logits add expected log
stick weights to expected log emissions. Subtract the global Beta and
categorical KL terms from the sum of local log normalizers for the ELBO.
Inactive categories share a logit with exact multiplicity.

Initialize near a random permutation of separate labels, seed 814181.
Use 32 full coordinate updates or 128 uniform minibatches without
replacement within a batch, size ceil(n/4), multiplying batch statistics
by n/batch and damping by (step+4)^−.65. Recompute full diagnostics every
four stochastic updates. Dense responsibilities remain quadratic when K
scales with n. The reported stick remainder is expected unallocated stick
weight under q, not a posterior approximation error bound.

On the [203-world oracle](evidence/oracle.jsonl), mean absolute pair error
ranges from .298 to .302 despite the ELBO staying below exact log evidence.
On Spend Network full-batch log loss is .006263 at both truncations, worse
than the training-rate baseline. Stochastic log loss is .02577 and .02514.
Its last maximum assignment changes exceed .54, indicating unresolved
optimization. These experiments qualify this initialization and schedule
only. All variational outputs abstain. Use the [corrected intervals](evidence/variational.jsonl)
which canonicalize sparse gold labels before resampling. Point estimates
and optimization histories match the earlier evaluation. No claim concerns
the authors' own implementation or large-scale throughput.

## Pair-energy acceleration

The [opt-in size buckets](../../crates/li-inference/src/population/kernel/grouped.rs)
apply only to the earlier constant-background pair law. Remove every block
touched by an incident measurement from its size bucket, accumulate its
exact correction and evaluate it separately. The other c blocks of size s
share mass c times the join weight times exp(s b). Choose a bucket by
mass, then a slot uniformly. Include a separate birth. A query into the
bucket uses the single-slot weight. The dominant term's complementary
mass excludes one slot, not the entire bucket.

There are at most floor((sqrt(8n+1)−1)/2) distinct positive sizes.
Swap removal with inverse positions gives constant-time membership
changes. After initialization the sweep uses O(n sqrt(n)+m+q) work for
m measured and q queried pairs. Capacity reservations for size s use
floor(n/s) slots, O(n log n) in total. Keep the old conservative work
charge plus a separate memory allowance. Comparison with the dense
conditional oracle covers 900 oriented marginal checks. The random
tape differs. Never replay a historical record with the new kernel.

At 4096 observations the [chain-graph probe](evidence/scale.txt)
evaluated 218,252 terms against 100,663,296 slot visits, reserving
2,498,720 instead of 1,446,048 bytes. One measured run took 3.02 ms
versus 379.23 ms. Timing includes different trajectories, four draws and
one queried pair. This is not a production speedup estimate. The latent
attribute code caps n at 512, scans all destinations and computes all
pair diagnostics. Its representation is independent of this optimization.

## Reproduction

Use the [signed remote procedure](../v2/Identity-Qualification.md#reproduce-from-a-signed-revision).
All Bazel tests use BuildBuddy Linux execution. In addition to the v3
suite run the five targets in each of the latent, precision and
variational groups, channel_audit, native, workspace_tests,
population_scale and latent_evidence. Installed scientific packages
are confined to qualification workers. Only direct package versions
are pinned for the additional scientific environment.

| Revision | BuildBuddy evidence |
| --- | --- |
| f3d5da9 | [Observation space and native tests](https://app.buildbuddy.io/invocation/b0c91802-6a76-4b34-a210-95ae39827f9d) |
| 3cd2784 | [Five transitions and joint oracle](https://app.buildbuddy.io/invocation/b5948cf7-2828-4129-ac91-97f109d3cf20) |
| 590a5eb | [Short study and all-feature workspace](https://app.buildbuddy.io/invocation/e2f6a187-2531-4113-a969-d2e88eed7ef9) |
| 56d12b8 | [Initial VI study, intervals superseded](https://app.buildbuddy.io/invocation/e4ac106a-7323-4c68-9ade-7ef3dad244cd) |
| b8985b8 | [Extended study](https://app.buildbuddy.io/invocation/0d8924c1-08c0-4ecc-a247-ee934c42e414) |
| b8db4f1 | [Grouped conditionals and resources](https://app.buildbuddy.io/invocation/ebd85fb4-7f26-4ae4-b832-8378b890fdb5) |
| cca8b17 | [Observation and proposal audit](https://app.buildbuddy.io/invocation/bfc3e479-6145-4fc4-a88e-2720847115a6) |
| dc76377 | [Corrected VI bootstrap](https://app.buildbuddy.io/invocation/c5b40111-63c4-409d-89df-187af099bd03) |

Collect lines beginning with a left brace from each scientific target,
short then long for chains, in lexical order within each group. Extract
the four ORACLE payloads from variational_known and the GROUP and SCALE
lines from population_scale. Timing is worker-dependent. The
[aggregate gate](../../qualification/latent/check.py) cross-checks the
pins, dimensions, decision gates, experiment matrix and resource counts.
It is separate from resampling or solver execution.
