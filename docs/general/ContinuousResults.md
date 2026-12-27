# K4 · Calibrated source intervals and the cost of a finite grid

**Continuous retention passed both recovery criteria in all seven
primary experiments.** At the same sample size the discrete model
predicted links more accurately for every tested combination of
sources when the true rates lay on its grid. The continuous model
won every comparison away from that grid. Neither finding selects
a model for an unknown source.

[Prospective specification](ContinuousProtocol.md) ·
[Mathematical review](MathContinuousResults.md) ·
[Boundary review](SecurityContinuousResults.md)

## What is held fixed?

In [K3](SourceResolutionResults.md), one report per source in each
verified pair left the rate order unidentified. K4 uses informative
verification. Each source supplies m verified pairs. Every pair
comes from a new entity. The reports share one latent category
and have independent distortion draws given that category. At
m=512 there are 1,024 entities and 2,048 reports. The static
four-category background Q, the coarsening and the conditional
distortion channel are known. The two ordered 4×4 pair count tables
are sufficient. The estimator never sees the latent categories.

Both priors share the same first and second moments for source rates,
including covariance across sources. They imply the same predictive
distribution for a single pair before training. The discrete rates
are 0.25 or 0.75. In the [continuous reference](../../benchmarks/identity/general/continuous_rates.py)
a shared random state chooses between two reflected beta densities.
The change concerns support and higher moments together. Test data
never set the support or the direction of sharing.

Each of the seven rate combinations used 1,000 independent repetitions.
Each repetition supplied the same reports to both estimators. Sizes 16,
128 and 512 use nested prefixes. There are 7,000 independent repetitions,
with 21,000 paired fits across sizes. The [full record](supplements/general_continuous_recovery.jsonl)
includes every stratum. A comparison within a stratum uses the same
truth and observations. It never uses an average over the seven truths
as a preference over real populations.

## Recovery

Empirical coverage of each source's nominal 95% equal-tail interval
must be 90–98%. Divide absolute bias by the sample standard deviation
of posterior means, then require the median of these two ratios to
be below 0.15. Each row has its own screen. Here are all primary
results, for 512 verified pairs per source.

| True rates | Continuous coverage 0 | Continuous coverage 1 | Median standardized bias | Grid coverage 0 | Grid coverage 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25, 0.25 | 93.9% | 95.4% | 0.14238 | 100% | 100% |
| 0.25, 0.75 | 96.2% | 95.0% | 0.14961 | 100% | 100% |
| 0.75, 0.25 | 94.0% | 94.9% | 0.07103 | 100% | 100% |
| 0.75, 0.75 | 95.3% | 93.8% | 0.11215 | 100% | 100% |
| 0.35, 0.65 | 95.1% | 95.2% | 0.10150 | 0% | 0% |
| 0.65, 0.35 | 94.7% | 95.2% | 0.09585 | 0.1% | 0% |
| 0.50, 0.50 | 95.3% | 95.6% | 0.10845 | 4.7% | 5.2% |

The margin is thin. At (0.25, 0.75) the two standardized biases
are 0.06487 and 0.23435. The prespecified median is 0.149609.
A stricter per-source limit would fail. With 1,000 repetitions the
Monte Carlo standard error of a 95% coverage rate is about 0.69
percentage points. Reversing the rates changes the observed bias
in these independent streams. There is no uniform recovery claim.
Equal true rates need not yield exactly equal posterior means in
a realized sample.

Neither model passes any stratum at 16 or 128 pairs per source.
At 128 pairs and rates (0.25, 0.25) the continuous median bias
is 0.0695, but source 0 coverage reaches 98.5%. On the grid, a
seemingly accurate estimate at high volume can have 100% coverage.
Off the grid the posterior can concentrate on a wrong endpoint.
This can also yield an enormous standardized bias because the
denominator is near zero. All three off-grid truths violate the
discrete model's support assumption by construction.

## Predictions on independent entities

For [each fit](../../benchmarks/identity/general/continuous_recovery.py)
predict a fresh two-report roster under M-EP(1,0) with prior link
probability 1/3. Integrate the rates and shared state. Evaluate Brier
and log loss under the generating law over both possible partitions
and all 16 report pairs. The results are expected losses for this
experiment. The Monte Carlo variation comes from training samples.
The three source designs are two reports from source 0, one from
each source, or two from source 1.

At 512 pairs per source both losses favor the discrete prior on all
12 on-grid comparisons and the continuous prior on all nine off-grid
comparisons. For these primary comparisons the smallest absolute
difference divided by its paired Monte Carlo standard error exceeds
6.29. The comparison directions are descriptive, with no simultaneous
claim. At 128 pairs the off-grid ordering already varies across losses.
Mean total variation of the continuous same-entity predictive table
from truth ranges from 0.0111 to 0.0187 rounded outwards at 512 pairs.
Single-report margins are Q by construction.

For one new report per source, these examples show the scale of the
differences. Parentheses give the paired Monte Carlo standard error
of continuous minus grid.

| Truth | Loss | True rates known | Grid | Continuous | Difference (SE) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.25, 0.75 | Brier | 0.204931 | 0.204931 | 0.205019 | +0.000089 (0.000004) |
| 0.25, 0.75 | Log | 0.596426 | 0.596426 | 0.596634 | +0.000208 (0.000010) |
| 0.50, 0.50 | Brier | 0.202504 | 0.205580 | 0.202547 | −0.003032 (0.000029) |
| 0.50, 0.50 | Log | 0.591044 | 0.598306 | 0.591153 | −0.007152 (0.000070) |

## Numerical checks and replay

Use the [BuildBuddy procedure](Implementation.md#reproduction-on-buildbuddy)
on signed revision `e3eb0a544b496ec8eaa8a26f9ed2151533fe0333`,
tree `bd5fed8e8c0ce101a1258547d412d10c521ee52d`.
The [five-target replay](https://app.buildbuddy.io/invocation/91a68a27-9f2a-4a7f-8467-ac7a1b220f60)
passed with test caching disabled. The input archive was matched
to 830 tracked files and modes plus 178 pinned authority files.
Run `//:general_continuous_tests`, `//:general_continuous_oracle`,
`//:general_continuous_recovery`, `//:general_resolution_oracle` and
`//:general_resolution_recovery`. The recovery computation including
generation took 4.19 seconds on a verified eight CPU and 32 GiB guest,
with peak RSS 310,184 KiB. Compilation and queue time are separate.

The [initial test](https://app.buildbuddy.io/invocation/30d10719-a479-4f58-bda6-02df58328257)
on 6bca5e4 plus test wiring failed on the missing module. The
[pre-scoring check](https://app.buildbuddy.io/invocation/3965aab2-3e9e-4ff0-bf89-1ac05282915f)
on a2b8493 passed the unit tests and [independent polynomial
oracle](../../benchmarks/identity/general/continuous_oracle.py).
The [oracle record](supplements/general_continuous_oracle.jsonl)
covers 262 cases and five thresholds. The largest discrepancy was
below 1.82e−12. In the simulations the two integration orders agreed
within 9.10e−13. Full integrals have polynomial exactness in exact
arithmetic. Split CDF integrals are numerical approximations.

The first [measurement](https://app.buildbuddy.io/invocation/0f67134a-3d5d-45c9-a3f7-e5b09c62406b)
and [archive check](https://app.buildbuddy.io/invocation/d449fac7-bdd6-4ffa-a7b9-f1e053f6645d)
predate the division counters. Both reviewers found the omission.
A [regression test](https://app.buildbuddy.io/invocation/dcc1558a-6baa-4695-a648-e8148d9c6910)
added to 8938bd5 reproduced it with a surviving minimum subnormal
divided by two. The revised accounting records 11,819 full-rule and
21,675 partial-rule losses at division in addition to 1,617,402
and 2,239,266 at exponentiation. The separate oracle counters record
2 and 32 at division. All grid endpoints, hyperstate weights, final
CDF tails, predictive masses and predictive outcome probabilities
remained positive. No uniform error guarantee follows. Replaying
the study preserved every earlier scientific value, including original
underflow counters. The [manifest](supplements/manifest.json) points
to the corrected records. The initial snapshots remain at 8938bd5.

The [corrected archive check](https://app.buildbuddy.io/invocation/4098df87-0719-49f3-952b-ee7b8f704185)
on `789199ecc6d8a3a7ff0094032d8535751fa860fc` reran both K4 records,
the K4 unit tests, both K3 controls and the archive gate without
test caching. All six targets passed. All 1,705 K4 numeric fields
outside worker, cost and timing metadata agreed exactly.

K4 uses only scientific Python on synthetic inputs. It changes no
production model, Rust admission bound, partition law or external
contract. There is no authorization to link entities, no estimate
under unresolved training membership, and no new real-panel
calibration or model selection. Abstention remains mandatory.
