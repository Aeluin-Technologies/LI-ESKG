# T5 preregistration — redrawing tables within trajectories at scale

## Question and frozen comparators

Does integrating the partition during trajectory updates and then
resampling every table improve agreement across chains? The
[T4 results](SetTruthPopulationResults.md) exposed large differences
between DP chains. T5 reuses those inspected simulated populations.
The experiment compares samplers conditional on a fixed prior and
measurement model. It cannot provide independent validation of a prior,
the trajectory support or calibration.

Use six isolated BuildBuddy jobs without test-result cache. Target
`truth_reseating_{n}_{arm}` runs
`python -m general.truth_reseating {n} {arm}` for each row and column
below. The links are the archived `indexed_collapsed` comparators from
T4 revision `67e45c25f5396c89bace227dad43edb062fb140c`. Do not rerun
T4, replace a missing result, pool priors or select a favorable run.

| Reports | M-EP(1,0) | DP(1) | All unordered pairs per draw |
| ---: | --- | --- | ---: |
| 504 | [mep](supplements/truth_population_504_mep.jsonl) | [dp](supplements/truth_population_504_dp.jsonl) | 126,756 |
| 864 | [mep](supplements/truth_population_864_mep.jsonl) | [dp](supplements/truth_population_864_dp.jsonl) | 372,816 |
| 4,096 | [mep](supplements/truth_population_4096_mep.jsonl) | [dp](supplements/truth_population_4096_dp.jsonl) | 8,386,560 |

Use the [T1 generator](SetTruthScale.md) and [T4 request](SetTruthPopulation.md)
unchanged. Check each arm's registered custom selection independently.
The common SHA-256 digest covers the sorted compact JSON with only
selection removed. Pin the following values from both archives at each
size. Any mismatch invalidates that workload.

| Reports | Common request SHA-256 |
| ---: | --- |
| 504 | `a5af3760e013ce25174b019d935572963f622edbb45ee1db1a568d0e387a3da6` |
| 864 | `65aa7408a44d7f9c3fda0212b1541594d28213b2f6c3fb4ac75c00b08403c722` |
| 4,096 | `5bd03f2176bb4a2a0567c4070fd5d1aab23e2dadb621010041a5a18d09df0175` |

## Intervention

Only the private entry point changes. Call
`licorne.general_truth_reseat_v1` once. Require origin
`set_trajectory_reseat_v1`, method `trajectory_reseat`, no publication
and mandatory abstention. Preserve all sources, trajectories, masks,
shock profiles, features, two global scenarios, guide order, monitored
queries, anchor and seed 20270111. Neither preparation nor inference
receives the simulation keys.

At the start of a sweep draw the common scenario conditional on the
current partition and all measurements, then one history per occupied
block conditional on that scenario, partition and measurements. Expand
these to the associated reports. Visit the reports in random order
after integrating out the partition.

For these zero-discount models, let θ be n under M-EP and one under DP.
With common scenario s and all other row trajectories fixed, the
conditional mass for assigning row i to history h is proportional to

    (count_without_i(h) + θ π_s(h)) × emission_s(i,h).

This update integrates the partition. Conditional on the resulting
history assignments and scenario, redraw Chinese restaurant tables
within each history using concentration θ π_s(h). Separate entities
may share the same history. A sweep can change many blocks at once.
The monitored pair estimator integrates the updated history in both
orientations. At the move of report i, the conditional match probability
with j equals the conditional mass for history h_j divided by
1 + θ π_s(h_j). Compute the opposing tail separately and retain strict
positivity in both directions. These conditional estimates support
diagnostics only. Score the actual redrawn worlds for all-pair counts.

This construction preserves the [same link ceiling](SetTruthCeiling.md).
The maximum conditional estimate must satisfy this ceiling within
1e−10. A finite draw frequency can exceed it. Never clip results or infer
posterior correctness from satisfying the bound.

## Measurement and refusals

Retain four chains of 512 warmup and 1,024 retained sweeps each. Keep
the chain-major order, 4,096 equal masses, canonical worlds, repeats
and paired scenario indices. The common seed does not synchronize
draws between methods. Use 8,000 guides for each standard workload and
200,000 at 4,096. Retain the same 16 original monitored pairs. Neither
guides nor diagnostics restrict the all-pair scoring frame.

Apply T4's sparse contingency and integer reconciliation to each chain
and the pooled population. Compare the five coassignment strata, TP,
FP, FN, TN, precision and recall from mean counts, and symmetric Binder
loss against simulation labels. Use T5 minus archived T4 for descriptive
differences where both values exist. Keep empty rates null. Compare
within-method ranges of the four chain recalls, original monitoring
gaps, available rank and folded split R-hat, bulk and tail ESS, mean
MCSE and counts of defined diagnostics. A constant trace retains its
veto. No diagnostic on the selected pairs certifies the whole frame.
These are sampled partitions and no identity decision is made.

Use identical limits of 100 billion solver units, 512 MiB solver payload,
16 MiB encoded input and 256 MiB private reply. Record the positive
method-specific work and byte reservations returned by Rust, rejecting
either above its limit. Do not require T4's indexed reservation. Compare
preparation, solver and codec, contingency, diagnostics, total elapsed
time and process peak RSS against the archives. Include aggregate
serialization in resource accounting. Keep the T4 infrastructure screen
of a verified eight-CPU, 32 GiB guest, at most 1,800 seconds and at most
16 GiB process RSS per job. Single-run time differences are descriptive.

Before measurement, check archived digests, prior and budget substitutions,
origin and method substitution, refusal flags, missing or noncanonical
draws, unequal masses, malformed scenarios, invalid reservations and
scoring reconciliation. Emit one private aggregate JSON line strictly
below 256 KiB with `protocol=T5_reseating`, `eligible=false`,
`abstain=true` and `publication=false`. A refusal or missing comparator
withholds a complete comparison. No raw worlds, report keys, histories,
per-pair events or labels leave the worker. No fallback or threshold
adjustment is permitted.
