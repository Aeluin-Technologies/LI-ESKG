# Does better sampling resolve competing identities?

**The DP chains agree much more closely. The identities remain
ambiguous.** At 4,096 observations the range of recall across four
DP chains fell from 14.71 to 0.53 percentage points. Precision in
the pooled draws was still 12.58%. The model assigns substantial
probability to merging distinct entities with the same history.
The roster-scaled model makes the opposite error. Keep both
results private and abstain.

## What changed

The [transition](SetTruthReseating.md) first draws a shared scenario
and one history per existing block. It updates row histories while
integrating out the partition, then redraws *every* block conditional
on the new histories. The [T4 comparator](SetTruthPopulationResults.md)
updates one row of the partition at a time. Both kernels target the
same law within each arm. The generators, report sets, priors, budgets,
guide lists, seed, queries and anchor are the same. The random paths
differ. The T4 populations were inspected before designing T5.

Rust callers select `Method::TrajectoryReseat` explicitly. The
[private binding](../../python/src/truth.rs) accepts the same request as
`general_truth_v1` through `general_truth_reseat_v1`. Replaying an
authorized journal entry requires the original method. The ordinary
router still selects exact enumeration through eight rows. The
200,000-guide workload exceeds the separate journal limit of 131,072.
It exercises the private solver and scoring path only.

## An independent calculation on eight observations

The [oracle](SetTruthReseatingOracle.md) enumerates 4,140 partitions
and separately sums 65,536 ordered assignments of four histories to
eight reports, each under two shared scenarios. The absolute difference
in log evidence between the two sums was at most 3.56 × 10⁻¹⁵.
All deterministic comparisons, including Rust and the score and anchor
reconstructions, were within 7.82 × 10⁻¹⁴. These tolerances do not
apply to the sample errors in the table.

| Prior | Mean pair error, draw indicators | Mean pair error, conditional | Maximum conditional error | Joint total variation | Tail ESS defined |
|---|---:|---:|---:|---:|---:|
| M-EP(1,0) | 0.004748 | 0.000836 | 0.002060 | 0.2795 | 2/33 |
| DP(1) | 0.006112 | 0.002194 | 0.009076 | 0.2891 | 3/33 |

The [two estimates](supplements/general_truth_reseat_oracle.jsonl)
share the same 4,096 draws. Conditioning helps on these 28 pairs,
while the empirical joint distribution of scenario and partition
remains visibly different from the oracle. Maximum errors for the
anchor summaries were 0.00317 or less under M-EP and 0.00818 or less
under DP. Neither diagnostic screen passed.

## Where the chains disagree

The [population protocol](SetTruthReseatingScale.md) uses four chains
of 512 warmup and 1,024 retained sweeps. Recall is measured on all
positive pairs after inference. Each range is the difference between
the highest and lowest chain recall in percentage points. R-hat and
bulk ESS report extrema among the defined diagnostics only. Sixteen
pair queries and five other traces are monitored. No trace was removed.

| DP reports | Recall range T4 → T5 | Max rank R-hat T4 → T5 | Max folded R-hat T4 → T5 | Min bulk ESS T4 → T5 | Tail ESS defined T4 → T5 |
|---:|---:|---:|---:|---:|---:|
| 504 | 22.17 → 1.38 | 1.1140 → 1.0009 | 1.1324 → 1.0009 | 28.84 → 3,845.73 | 2 → 4 |
| 864 | 34.34 → 0.91 | 1.3764 → 1.0015 | 1.1360 → 1.0015 | 8.98 → 3,247.27 | 3 → 5 |
| 4,096 | 14.71 → 0.53 | 1.6601 → 1.0001 | 1.5022 → 1.0005 | 6.57 → 3,720.33 | 2 → 5 |

At 4,096 the maximum DP gap on empirical pair frequencies fell from
0.41699 to 0.03613. The conditional gap fell from 0.41441 to 0.01323.
The 16 missing tail diagnostics still prevent a convergence claim.
M-EP already had recall ranges under 0.01 point. Its three T5 jobs
have 10, 5 and 3 defined tail estimates out of 21. Small gaps can
coexist with negligible probability of almost every true link.

## What the sampled partitions contain

Counts are averages over retained partitions. Precision and recall
use pooled counts. Binder measures pair disagreement against the
simulation labels. There was no decision or automatic merge.

| T5 reports and prior | True joins | False joins | Precision | Recall | Binder | T4 → T5 seconds | T5 peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [504 M-EP](supplements/truth_reseating_504_mep.jsonl) | 288.72 | 141.06 | 67.178% | 0.565% | 0.40222 | 7.73 → 2.45 | 316,256 |
| [504 DP](supplements/truth_reseating_504_dp.jsonl) | 36,806.14 | 17,782.22 | 67.425% | 71.983% | 0.25331 | 3.78 → 2.29 | 306,528 |
| [864 M-EP](supplements/truth_reseating_864_mep.jsonl) | 195.93 | 346.56 | 36.117% | 0.382% | 0.13804 | 11.36 → 4.34 | 398,972 |
| [864 DP](supplements/truth_reseating_864_dp.jsonl) | 37,774.41 | 65,494.86 | 36.579% | 73.617% | 0.21199 | 11.42 → 2.51 | 340,656 |
| [4,096 M-EP](supplements/truth_reseating_4096_mep.jsonl) | 273.59 | 1,831.13 | 12.999% | 0.089% | 0.03683 | 85.08 → 23.93 | 1,150,220 |
| [4,096 DP](supplements/truth_reseating_4096_dp.jsonl) | 217,359.08 | 1,511,062.76 | 12.576% | 70.725% | 0.19090 | 31.92 → 19.16 | 648,008 |

The largest panel contains 8,386,560 unordered pairs. Six entities
with 320 observations each contribute 306,240 of the 307,328 positives.
DP joins 70.73% of the within-long and 70.66% of the within-short
pairs. It also joins 20.12% of the 4,177,920 long–short negatives.
M-EP joins only 0.0871% of the 1,088 within-short positives. Its
[link ceiling](SetTruthCeiling.md) is unchanged. DP Binder loss fell
only on the largest frame. Matching the posterior more closely does
not supply missing information about the underlying entities.

All six T5 workers met the reference guest and resource checks.
Times include preparation, inference, transport, scoring and
diagnostics. These are single measurements with no timing intervals.
Reused panels, a single seed and missing diagnostics preclude broad
speed, accuracy or calibration claims.

## Evidence and reproduction

Follow the [BuildBuddy procedure](Implementation.md#reproduction-on-buildbuddy)
on signed revision `af9f8e3d817b00142353576f91cba3f8cb2e3e11`,
tree `771dbbfe976cecd319f8a3495131cf606d428604`. The
[test-only overlay](https://app.buildbuddy.io/invocation/6f8076ed-1fcf-43f1-a111-a9f827513336)
on 189776c first exposed the missing method. The
[admission run](https://app.buildbuddy.io/invocation/0a9dd252-15d8-4f5a-91b2-7edab2702627)
includes native and workspace tests. The
[nine-target run](https://app.buildbuddy.io/invocation/08729ced-a045-45d2-84c5-532996195a05)
used `//:general_truth_{reseat_oracle,reseat_oracle_tests,reseating_tests}`
and `//:truth_reseating_{504,864,4096}_{mep,dp}`. Disable test-result reuse.
The [manifest](supplements/manifest.json) pins seven aggregates.
At 9dacb53 the [archive checks](https://app.buildbuddy.io/invocation/53634e7b-0443-494e-8beb-aa4558092ce5)
verify both series. Run `//:supplement_evidence` to obtain the six
T5 minus T4 contrasts in the test log, preserving undefined rates.

[Mathematical review](MathSetTruthReseating.md) ·
[Boundary review](SecuritySetTruthReseating.md) ·
[Mathematical results review](MathSetTruthReseatingResults.md) ·
[Boundary results review](SecuritySetTruthReseatingResults.md)
