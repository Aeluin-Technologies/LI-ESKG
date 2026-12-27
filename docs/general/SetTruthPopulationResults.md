# Which prior can represent long entity histories?

**Neither tested combination qualifies.** A fixed set of four possible
trajectories is shared by many entities. With θ=n the law makes any
particular link very unlikely. With θ=1 many reports sharing a history
end up together even when they came from different entities.
The [design](SetTruthPopulation.md) changes only the prior. It tests
the same three synthetic populations already inspected in T1.

## A limit before any chain runs

The [calculation](SetTruthCeiling.md) applies to both priors at zero
discount. The smallest tilted trajectory mass is 0.1973247181. If all
emissions identify a trajectory perfectly, they can still leave different
blocks with that same trajectory observationally indistinguishable.
The upper bound on a link is 1/(1+θ min π), including every scenario.

| Reports | M-EP(1,0) upper bound | DP(1) upper bound | True pairs / all pairs |
|---|---:|---:|---:|
| 504 | 0.99550% | 83.51953% | 51,132 / 126,756 |
| 864 | 0.58313% | 83.51953% | 51,312 / 372,816 |
| 4,096 | 0.12357% | 83.51953% | 307,328 / 8,386,560 |

The M-EP bound is strictly below 1/2 for all three rosters.
Every pair joined would increase expected symmetric Binder loss.
The unique optimum among unrestricted decisions is therefore the
all-singleton partition under those conditional models. This
conclusion does not depend on MCMC convergence. It says nothing about
the correct partition in the simulated population. For DP the bound
does not determine the optimum. Changing costs or introducing
constraints changes the decision question. No action was taken.

## Entire simulated populations

The T1 guide-based queries at 4,096 contained no positive pair. Sparse
contingency counting now covers every unordered pair in every retained
draw. Evaluation uses the hidden labels after inference. The two
arms at each size share the canonical input digest outside the
selection. Each arm has 4,096 equal-weight worlds in four chains.
Ratios use mean counts. Binder is normalized disagreement against the
fixed truth, averaged over posterior draws. These figures describe
draws before any decision. They cannot certify an estimator or a
publication rule.

| Reports | Prior | True joins | False joins | Precision | Recall | Binder | Recall by chain, range |
|---:|---|---:|---:|---:|---:|---:|---:|
| [504](supplements/truth_population_504_mep.jsonl) | M-EP | 289.54 | 141.89 | 67.111% | 0.566% | 0.40222 | 0.562–0.570% |
| [504](supplements/truth_population_504_dp.jsonl) | DP | 37,665.41 | 18,238.10 | 67.376% | 73.663% | 0.25012 | 65.592–87.762% |
| [864](supplements/truth_population_864_mep.jsonl) | M-EP | 195.95 | 346.89 | 36.098% | 0.382% | 0.13804 | 0.381–0.384% |
| [864](supplements/truth_population_864_dp.jsonl) | DP | 36,427.13 | 63,456.06 | 36.470% | 70.991% | 0.21013 | 54.895–89.233% |
| [4,096](supplements/truth_population_4096_mep.jsonl) | M-EP | 273.77 | 1,828.66 | 13.022% | 0.089% | 0.03683 | 0.08889–0.08918% |
| [4,096](supplements/truth_population_4096_dp.jsonl) | DP | 221,991.70 | 1,528,020.74 | 12.685% | 72.233% | 0.19237 | 63.845–78.557% |

The high prevalence on the smallest workload reflects the 51,040
pairs from a single long entity. Its precision does not transfer to
a population of many distinct entities. At size 4,096 the six long
entities account for 306,240 of the 307,328 positive pairs. The
remaining 1,088 positives each come from a different two-report
entity. Averaging over all positives can hide an entire stratum.

| Pair stratum at 4,096 | Pairs | M-EP co-assignment | DP co-assignment |
|---|---:|---:|---:|
| Same long entity | 306,240 | 0.0891% | 72.2328% |
| Same short entity | 1,088 | 0.0878% | 72.2401% |
| Distinct long entities | 1,536,000 | 0.0151% | 12.3299% |
| Distinct short entities | 2,365,312 | 0.0243% | 20.6679% |
| Long with short | 4,177,920 | 0.0245% | 20.3396% |

DP joins about 849,772 false long–short pairs per draw at 4,096.
M-EP retrieves fewer than one of the 1,088 within-short links per
draw on average. A low Binder score can accompany almost total
fragmentation when most pairs are negative. Changing the concentration
alone does not protect distinct entities that share the same history.

## Convergence and cost

Individual DP chains at 504 and 864 reach 87.76% and 89.23% recall,
above the exact 83.52% ceiling on expected recall. The ceiling applies
to the exact posterior average. Finite, correlated samples can exceed
it. No empirical result was clipped or discarded.

All six jobs used the same four-chain schedule and 16 original
diagnostic queries per size. They were indeterminate. On DP the
largest available rank-normalized split R-hat was 1.114, 1.376 and
1.660 respectively. The corresponding minimum bulk ESS was 28.84,
8.98 and 6.57. At size 4,096 only two of 21 monitored DP traces had
defined tail ESS. Only three did for M-EP. Retain the veto despite
the small gaps between empirical M-EP recall estimates. No joint
uncertainty interval treats pairs or chains as independent replicates.

All reference guest and resource checks passed. At 4,096,
including preparation, inference, decoding and evaluation, M-EP took
85.08 seconds with 1,149,036 KiB peak RSS. DP took 31.92 seconds
with 647,060 KiB peak RSS. Sparse contingency accounting took 5.69
and 3.28 seconds respectively. There was no dense pair matrix. These
are single measurements on this particular simulated support.

## Reproduction and follow-up

The [admission run](https://app.buildbuddy.io/invocation/54acc1ac-50f3-4b95-8056-cb4c077c6b7c)
and [nine-target study](https://app.buildbuddy.io/invocation/9a6eb652-29b5-4dab-b10e-ec4554b408f6)
use signed revision `67e45c25f5396c89bace227dad43edb062fb140c`,
tree `227f24ef207ac5ba9c2ace3ceadccfa2c50f9a79`.
Use the [BuildBuddy procedure](Implementation.md#reproduction-on-buildbuddy)
with that revision and
`//:general_truth_{ceiling,overlap,population}_tests` before adding
`//:truth_population_{504,864,4096}_{mep,dp}`. The [manifest](supplements/manifest.json)
pins the six records. See the [mathematical assessment](MathSetTruthPopulationResults.md)
and [boundary assessment](SecuritySetTruthPopulationResults.md).

The separate Rust [preflight](SetTruthUsage.md#inspect-the-proposed-design-before-sampling)
was added at `eb2d99bb1ecc7282d785779c5793eb7d61778f02` after the comparison.
It makes the model limitation available before a host spends its
sampling budget. The original measurements used the independent
[Python calculation](../../benchmarks/identity/general/truth_ceiling.py).
The verification checks both the roster-scaled and fixed concentrations.
The host remains responsible for authorization and prior selection.
