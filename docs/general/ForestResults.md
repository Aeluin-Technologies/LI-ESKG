# Does joint copying help when inference is exact?

**The observed dependence between copying depths gives no consistent gain.**
Against a control preserving each field's copying frequencies, joint copying
has higher log-loss on Spend, Restaurant and Abt–Buy with paired 95% intervals
above zero. None of the twelve paired loss intervals lies entirely below
zero. These are pointwise intervals on reused panels. No model is selected.

[Protocol and normalization](ForestProtocol.md) · [Scientific implementation](../../benchmarks/identity/general/forest.py) ·
[Independent mathematical review](MathForestResults.md) · [Boundary review](SecurityForestResults.md)

## What is identified

Each row either starts a block or inherits a single earlier row's identity.
A child may copy zero, three or twelve leading Unicode scalars per field.
Background draws can also repeat values from unrelated records. Both
channels use exactly the same projected records, background, masks,
M-EP(1,0) prior, parent mechanism and 100 order hypotheses. Only the
dependence between the two copying depths changes. Both fields share the
parent even in the independent-depth control. The copy frequencies are a
training-only proxy based on complete linked pairs. Chance matches can
affect this proxy and large groups contribute more pairs.

For each order the parent choices factor given observed reports. An exact
recursion evaluates both tails, including indirect links. Evidence weights
then give the posterior over the prespecified multiset of orders. This
eliminates chain mixing as a source of discrepancy **for this target**.
It does not diagnose the earlier latent-trajectory or literal-urn samplers.
The experiment changes the observation law as well as the inference method
relative to those studies.

## Calibration and proper scores

Here Δ is the percentage change in the joint channel's loss relative to
the frozen full-field Splink control. Lower is better. Each row links to
all four predictions' aggregate scores, calibration bins, precision and
risk–coverage summaries, paired intervals and resource use.

| Panel | Links / queries | Joint Brier | Δ Brier | Joint log-loss | Δ log-loss | ECE | Slope |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Spend](supplements/forest_sn.jsonl) | 88 / 126,756 | .001049 | +189.73% | .004173 | +33.37% | .001431 | .739 |
| [Restaurant](supplements/forest_restaurant.jsonl) | 43 / 126,756 | .000147 | +47.11% | .000868 | +39.70% | .000600 | .987 |
| [Cora](supplements/forest_cora.jsonl) | 169 / 13,530 | .003158 | +44.42% | .011553 | −16.20% | .003062 | 1.232 |
| [Abt–Buy](supplements/forest_abt_buy.jsonl) | 257 / 65,280 | .007035 | +80.44% | .026200 | +2.42% | .011088 | .634 |
| [Amazon–Google](supplements/forest_amazon_google.jsonl) | 138 / 54,300 | .002354 | −2.86% | .013086 | −23.06% | .002113 | .927 |
| [DBLP–ACM](supplements/forest_dblp_acm.jsonl) | 228 / 65,095 | .000534 | +42.05% | .002479 | −17.00% | .000779 | 1.113 |

Only Restaurant and Amazon–Google pass both calibration thresholds.
Amazon–Google alone has both point losses below Splink. The joint minus
Splink Brier interval [−.000372, .000335] includes zero. Its log-loss
interval [−.005478, −.002105] favors the joint channel. In bibliography,
both point log-loss gains coexist with substantially worse Brier scores.
The prevalence of negative pairs keeps ECE small even with many false
positive predictions. An average precision of .930 on Restaurant does
not offset the larger losses there.

The 2,000 paired entity draws condition on the fits, the observed roster
predictions, the published component interpretation and the fixed order
list. They exclude training and design uncertainty. The minimum complete
training support is only 19 positive pairs on Restaurant. No extrapolation
to new sources or cross-domain simultaneous contrast is justified.

## Dependence on order

Pair range means maximum minus minimum across the conditional probabilities
after restoring original row coordinates. It uses every order irrespective
of posterior weight. Concentration is the reciprocal sum of squared
posterior order weights. It describes the 100 indices, including possible
duplicates. It cannot certify coverage of all permutations or MCMC precision.

| Joint channel | Largest weight | Concentration | Mean range | Max range | Range > .10 |
|---|---:|---:|---:|---:|---:|
| Spend | .234 | 7.06 | .001408 | .581 | 328 |
| Restaurant | .049 | 55.04 | .000430 | .374 | 94 |
| Cora | .711 | 1.87 | .002962 | .374 | 128 |
| Abt–Buy | .611 | 2.51 | .011279 | .390 | 3,520 |
| Amazon–Google | .653 | 2.22 | .006455 | .509 | 737 |
| DBLP–ACM | .343 | 7.11 | .000664 | .595 | 51 |

Of 451,717 queries, 4,858 have a joint range above .10 and 4,063 exceed
it under independent depths. These are order effects, distinct from the
[interchain gaps](GroupResults.md) under a different model. Chronology,
source-specific collection processes and informative missingness remain
untested here. These are private bounded calculations with square scratch
and cubic recurrence work. No large-roster throughput claim follows.
Abstention, publication denial and all existing scientific vetoes remain.

## Reproduction

The [initial failing test](https://app.buildbuddy.io/invocation/8cc59643-8371-4000-93b1-494f1743a4e9)
preceded the [passing oracle](https://app.buildbuddy.io/invocation/2d2ad5d2-2a62-4747-a1f2-618137484985)
at `1fbac99`. The finite-alphabet oracle visits all 40,320 parent vectors
for eight rows per tested order, including all 4,140 partitions. Tests
compare partition probabilities, both marginal tails and log evidence
with absolute error below 1e-10. They separately sum the observation law
over all two-row outcomes on a finite alphabet and check missing masks.

The [seven-target run](https://app.buildbuddy.io/invocation/01ca10f5-efcc-4c03-b52a-022f1359b7ae)
at `674d2dc5d76988ea5c1a1b3889d8e60c6dad8636` used the [pinned procedure](Implementation.md)
and no test-result reuse. Select `//:general_forest_tests` and all six
`//:forest_*` entries individually as listed in the [manifest](supplements/manifest.json).
All 544 staged files matched their Git blobs and modes. The worker took
2.83–13.60 seconds per frame including acquisition, preparation, controls
and resampling. Peak reported RSS was 399,680 KiB. These process counters
exclude compilation, package setup and remote queueing.

The numerical review prompted a [targeted regression test](https://app.buildbuddy.io/invocation/912074f5-b5b9-4cda-8008-4ac18b21466c).
With small urn strength and no earlier present observations, adding the
strength to the cumulative count before removing the current row changed
log evidence by 2.88 × 10⁻¹¹. Subtracting in integers first resolves this.
The [eight-target replay](https://app.buildbuddy.io/invocation/c57cc751-5635-4a29-8de9-75f6b94e37c3)
at `d73540d0e2a00efa82c4307dec37ccc5119c08d5` ran all six unit tests,
the six panels and the aggregate integrity check. Across 1,920 numerical
comparisons with the frozen outputs the largest absolute difference
was 2.23 × 10⁻¹⁶ or less after excluding timing and resource metadata.
