# X3 — Estimating a link after integrating both endpoint assignments

**Retain abstention.** On 100 fresh synthetic populations, joint
conditioning reduced error against exact posterior probabilities for
each of the five samplers on average. Two individual guided split runs
worsened relative to the within-sweep estimator. The additional step cost
7.63–9.69 times the corresponding sampler call time by method. Neither
the underlying chain nor the observation model changed. The original
convergence screen failed on every run. No model or decision is promoted.

[Preregistered law and study](PairConditionProtocol.md) ·
[Mathematical review](MathPairConditionResults.md) ·
[Boundary review](SecurityPairConditionResults.md)

## Independent checks

The [grouping oracle](../../benchmarks/identity/general/pair_oracle.py)
multiplies observation probabilities and partition factors for every
complete world before conditioning. The [first successful run](https://app.buildbuddy.io/invocation/41279d3c-2963-41e5-ba49-607dd1783743)
preceded sampling. Across 35 cases (2–8 rows and five prior settings),
690,045 world-query combinations formed 35,335 restriction classes.
Each class gave identical X3 results regardless of the erased assignments.
These checks cover both conditional probabilities, both unconditional
means and the total variance identity. At 12 and 13 rows, 20 further
controls enumerated 10,690 placements including uninformative reports,
two sources, missing values, four scenarios, reversed row order and
changed common offsets. The maximum absolute discrepancy was
3.997 × 10⁻¹⁵. Rare positive tails had maximum relative error below
9 × 10⁻¹⁴. The 16-field nonrepresentable case returned no result.

The first native neutral test had a faulty expectation. The prior
marginal 1/(θ+1) averages over the remaining partition. With m=n−2
rows remaining in blocks of sizes s, the conditional probability of
linkage under DP(θ) is

    (θ + Σ s(s+1)) / ((θ+m)(θ+m+1)).

Both reports can join the same old block or form a new one together.
The separation numerator is θ(θ+2m)+m²−Σ s². The
[corrected test](../../crates/li-inference/tests/subset.rs) uses
θ=n/2 even after erasure, checks both tails through n=864 and includes
cancellation and resource bounds. The solver did not change for this fix.

Both reviewers asked whether the generic refusal could instead be due
to the schema. The [native follow-up](https://app.buildbuddy.io/invocation/f123049d-d35b-44c9-8006-9235674dea74)
at `76631d3e278cd6e6c4632e075d0466f5980d435d` compiled the same
13-row design twice. It matched the tiny analytical probability at
source error 10⁻⁶ and required `SolveError::Numeric` at 10⁻¹².
Only the test changed. The private wire continues to use generic errors.

## Precision on fresh synthetic populations

The [simulation](../../benchmarks/identity/general/pair_study.py) used
100 independent 12-row populations in namespace `20270103/X3`. The
scenario counts were 11, 26, 37 and 26. Each method used the same
roster, registered M-EP(0.25, 0), finite observation law and four chains
of 512 warmup plus 1,024 retained sweeps. Each estimator used the same
run. The first eight of the 66 queries were critical. X1 supplied the
exact probabilities for the full roster without access to the realized
assignments. Retain the distinction between an accurate probability
estimate under that law and a good prediction of held-out labels.

### Errors against X1

Mean squared errors and differences in this table are multiplied by
10⁶. E counts links in retained draws. W averages the two within-sweep
conditional updates. X3 integrates the two assignments jointly after
each retained sweep. Differences are X3 minus the named comparator.
Intervals are paired 95% percentiles using the same 2,000 resampled
sets of 100 whole populations across all methods and contrasts.

| Sampler | E | W | X3 | X3 − E [95%] | X3 − W [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auxiliary | 40.880 | 14.366 | 3.816 | −37.06 [−41.05, −33.48] | −10.55 [−12.39, −8.91] |
| Partial | 38.118 | 12.676 | 3.187 | −34.93 [−38.46, −31.83] | −9.49 [−11.36, −7.97] |
| Collapsed | 41.396 | 14.107 | 4.636 | −36.76 [−40.61, −33.20] | −9.47 [−11.29, −7.79] |
| Uniform split | 35.091 | 9.904 | 2.619 | −32.47 [−35.09, −29.95] | −7.28 [−8.30, −6.32] |
| Guided split | 35.330 | 8.919 | 2.388 | −32.94 [−36.21, −30.05] | −6.53 [−7.93, −5.39] |

By sampler, X3 reduced mean squared error by 88.80–93.24% against E
and 67.14–74.86% against W. X3 improved on E in all 500 paired runs.
It improved on W in 498 and worsened in two guided split runs. No ties
at the 10⁻¹⁴ tolerance. These are repeated methods on the same 100
independent populations. The tower property gives no guarantee of
reduced autocorrelation or improved performance per second.

| Sampler | X3 mean absolute error | Worst X3 pair error | Both sides / 6,600 | Critical / 800 | All 66 / 100 rosters | Over twice MCSE, all / passing subset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Auxiliary | 0.001119 | 0.012590 | 6,563 | 799 | 96 | 367 / 366 |
| Partial | 0.001025 | 0.010511 | 6,549 | 795 | 93 | 333 / 332 |
| Collapsed | 0.001202 | 0.012061 | 6,543 | 797 | 95 | 391 / 391 |
| Uniform split | 0.000970 | 0.008374 | 6,533 | 794 | 94 | 295 / 295 |
| Guided split | 0.000898 | 0.010720 | 6,572 | 800 | 95 | 264 / 264 |

Each side had 6,600 defined mean MCSEs per method. The final column
reports two counts per side, identical here for linkage and separation.
There were 1,650 exceedances among 33,000 estimates per side and 1,648
among the 32,760 pairs passing both screens. These dependent comparisons
are a precision diagnostic without a coverage guarantee. The two sides
can have different constant inclusive quantile indicators in the presence
of ties. Of the 240 failed pairs, 238 had a constant component on the
link side and two on the separation side. No half-chain had numerical
range ≤10⁻¹⁰. The largest X3 chain gap was 0.03732 or less. All
3,985 passing critical pairs are included in the 32,760. In 473 of 500
runs all 66 X3 monitors passed. **All 500 original screens remained
indeterminate** with at least one constant diagnostic component. The
maximum empirical gap reached 0.12207 for auxiliary Gibbs.

### Labels and cost

There were 1,621 true links among 6,600 evaluated pairs. No synthetic
estimator returned a zero tail. The exact probabilities scored 0.128386
Brier and 0.397335 log-loss against the realized labels. X3 ranged
from 0.128290 to 0.128416 Brier and 0.397083 to 0.397471 log-loss.
In four methods W had lower realized log-loss than X3, despite larger
error against X1. These small differences do not select a model. Each
[aggregate](supplements/general_pair_study.jsonl) retains all score
summaries, losses, extrema and paired intervals.

Across workers, the 500 solver calls including transport took a summed
52.45 seconds. X3 with transport took another 438.85 seconds, excluding
diagnostics. The three-worker study elapsed time was 233.62 seconds.
These are different time bases. The parent RSS and CPU counters exclude
child processes. No full-job peak memory claim follows. Returning
270,336 probability pairs per run is a research cost. There is no
production recommendation or speedup claim.

## Six public controls

All six [pinned L1 splits](Supplements.md) reproduced every empirical
and within-sweep score on the typed v2 projection over **451,717**
queries, including infinite empirical log-loss on each panel. They
also reproduced the original and within-sweep diagnostic summaries.
Only the original 32 monitors per panel were reconditioned, using all
rows and the same four chains of 256 draws after 128 warmup sweeps.
The first eight monitors remained critical.

| Panel | Rows | Queries | Empirical zero tails on monitors | Within-sweep sides passing / 64 | X3 pairs passing both / 32 | Max absolute X3 vs within-sweep | X3 seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spend Network | 504 | 126,756 | 3 | 31 | 32 | 0.0000857 | 13.46 |
| Restaurant | 504 | 126,756 | 6 | 53 | 32 | 0.0000828 | 13.70 |
| Cora | 165 | 13,530 | 0 | 34 | 32 | 0.0001869 | 2.19 |
| Abt–Buy | 511 | 65,280 | 8 | 33 | 32 | 0.0000701 | 13.46 |
| Amazon–Google | 512 | 54,300 | 7 | 36 | 32 | 0.0001063 | 6.96 |
| DBLP–ACM | 512 | 65,095 | 8 | 63 | 32 | 0.0001770 | 14.05 |

Within-sweep and X3 estimates had no zero tail among these monitors.
The ordinary empirical estimate had 32. The largest absolute difference
between X3 and empirical means was 0.00570. The within-sweep diagnostic
passed 250/384 sides. X3 passed 384/384, including both sides on all
48 critical monitors. The largest rank and folded split R-hat were
1.005991 and 1.005871. Minimum bulk and tail ESS were 624.33 and 604.56.
Maximum MCSE was 0.00001321 and maximum chain gap was 0.00006128.
No half-chain triggered the numerical veto and no panel was refused.
Worker process peak RSS reached 360,308 KiB. Timings cover only X3
post-processing with serialization, excluding diagnostics and sampler time.

These are selected monitors from a fixed random sample, with no known
exact posterior for these panels. The comparison measures estimator
agreement and precision conditional on the fitted projection. It says
nothing about systematic model error or the other 451,525 queries.
The six original diagnostics remain indeterminate. No all-query X3
log-loss, calibration, generalization or throughput claim follows.

## Reproduction and authority

The [10-target study](https://app.buildbuddy.io/invocation/19cef4ea-f3c1-47f0-adeb-c297ba693f20)
used signed revision `a0d356f3f4df2e90d84f896c401cee90dee16bf0`.
The 638 tracked files matched tree `30515207bfb4abe8442b70f38718350e113bc8fd`
along with the pinned GOL files and Galadril schema staged separately.
Use the [BuildBuddy procedure](Implementation.md) with that revision,
`--jobs=10`, test-result reuse disabled and the following targets.

```text
//:native //:general_pair_tests //:general_pair_oracle //:general_pair_study
//:pair_sn //:pair_restaurant //:pair_cora
//:pair_abt_buy //:pair_amazon_google //:pair_dblp_acm
```

The [manifest](supplements/manifest.json) binds eight aggregate files.
The [evidence check](https://app.buildbuddy.io/invocation/55e454fc-83df-4988-8f3a-126c73e35e4b)
on `ed38628` checks the frozen denominators, both negative outcomes
and every historical control. The ordinary pinned Linux workers did
not verify the separate reference hardware profile.

The [Rust interface](../../crates/li-inference/src/population/general/subset/condition.rs)
and `general_pair_condition_v1` require host-authorized observations,
the exact prior, ordered canonical draws and sorted queries. A trusted
host must authenticate the roster and every sample and protect both
tails, including their order. The postprocessor grants no access rights
and creates no identity, receipt or publication. No trace or individual
prediction is in the aggregate archive.
