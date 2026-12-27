# U1 — Learning from uncertain training partitions

**In this simulation, reviews improve estimation of the shared parameter.
The forecast evidence is inconclusive.** Across 1,000 draws, complete
review increases mean mass on the generating scenario from 0.5274 to
0.6051 compared with unlabelled learning. The 95% paired interval for
the change in forecast log loss spans −0.000759 to +0.000427. No review
policy is selected. Every result remains private and ineligible.

## What is learned

The [prospective design](LearningProtocol.md) and its independent
[mathematical](MathLearning.md) and [boundary](SecurityLearning.md)
reviews were signed at `84b5c52`. A grid cell jointly controls the
probability of equal latent bits and the probability of a shared quality
failure within a row. Its four values have prior probabilities 0.15,
0.25, 0.25 and 0.35. They occurred 142, 263, 264 and 331 times.
Independent training experiments and a fresh prediction population share
the same cell. The two sources, mask law, review error rates, grid and
M-EP(1,0) parameters are known.

The [Rust update](../../crates/li-inference/src/population/general/learning.rs)
sums over every partition for each complete experiment. Its prior denominator
includes partitions incompatible with later reviews. It multiplies experiment
evidences conditional on one scenario, then uses its prior once. All
scenario weights enter the joint forecast mass before normalization.
A forecast can therefore change beliefs about its own partition without
changing the reported training weights. Equal likelihoods leave prior
odds unchanged. Competing grid cells remain explicit.

The separate [Python interface](../../python/src/learning.rs)
`general_learn_v1` accepts a single typed training projection, ordered
experiment sizes and local reviews, new observation rows, selection,
queries and a combined solver allowance. See the [request example](../../benchmarks/identity/general/learning_design.py).
Each of 1–64 training populations and the prediction population must
have two to eight observations. The upper limit is 512 training rows.
Do not divide a larger dependent population into artificial groups.
No reviews of prediction rows, retrieval scores, guides or raw emission
tables enter the update. The host must authorize the complete extraction,
establish population independence and authenticate review provenance.
The binding cannot verify these facts or grant publication rights.

## Matched outcomes

Each draw used twelve independent four-row training populations, then
fifteen pairs from six new rows. Single-pair reviews select the same
uniform pair in each population. Noisy reviews have sensitivity 0.85
and false-positive probability 0.15. Complete review verifies all six
pairs per training population. The information oracle receives the true
grid cell. The [simulation](../../benchmarks/identity/general/learning.py)
saved [aggregates](supplements/general_learning.jsonl) for all 1,000
draws. No prediction label enters training.

| Information | Mean true mass | Multiclass Brier | Log loss | Mean set size | Mean set mass | Inclusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | .26890 | .73220 | 1.34746 | 4 | 1 | 1 |
| Unlabelled | .52744 | .46532 | .79254 | 2.594 | .98611 | .987 |
| One noisy pair | .53515 | .45461 | .77753 | 2.582 | .98615 | .987 |
| One verified pair | .55210 | .43594 | .75031 | 2.528 | .98558 | .981 |
| Complete | .60505 | .39674 | .67446 | 2.332 | .98505 | .982 |
| Known grid cell | 1 | 0 | 0 | 1 | 1 | 1 |

The smallest highest-mass set reaching 95% includes the entire cutoff
tie. Discrete mass overshoots 95%. Inclusion is averaged over the generating
prior. It cannot certify 90–98% fixed-parameter coverage. See [H2](RecoveryResults.md)
for a separate verified-group recovery experiment.

| Forecast | Binary Brier | Log loss | ECE | Slope | Average precision | False / offered at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | .114430 | .378499 | .006101 | .91207 | .23379 | 0 / 0 |
| Unlabelled | .114289 | .377447 | .006268 | .91392 | .23748 | 8 / 9 |
| One noisy pair | .114277 | .377378 | .006151 | .91383 | .23718 | 9 / 10 |
| One verified pair | .114231 | .377194 | .005179 | .91412 | .23832 | 9 / 10 |
| Complete | .114301 | .377266 | .006349 | .90250 | .23729 | 11 / 12 |
| Known grid cell | .114011 | .375233 | .005840 | .91671 | .24088 | 19 / 23 |

There were 2,103 positive pairs among 15,000. The last column describes
hypothetical pairwise thresholding. Every learned arm meets the pooled ECE
and slope thresholds here, yet most positive offers would be wrong.
At confidence 0.75 or higher, every retained action is a separation.
An empty denominator gives no false-merge risk estimate. The full bins
and risk–coverage curves are in the aggregate. No pair is accepted.

## Paired effects

Each entry is arm minus unlabelled, followed by its pointwise 95%
percentile interval from 2,000 common resamples. The resampling unit
includes the grid draw, twelve training experiments and whole forecast.
Parameter values use natural loss units. Forecast differences below
are **multiplied by 1,000** for readability.

| Arm | Parameter Brier | Parameter log loss | 1,000 × pair Brier | 1,000 × pair log loss |
| --- | ---: | ---: | ---: | ---: |
| Prior | +.26688 [.24375, .28889] | +.55492 [.51245, .59691] | +.141 [−.111, .372] | +1.051 [.136, 1.928] |
| Noisy | −.01072 [−.01626, −.00519] | −.01500 [−.02369, −.00675] | −.012 [−.045, .023] | −.069 [−.206, .077] |
| Verified | −.02939 [−.03959, −.01995] | −.04222 [−.05627, −.02854] | −.058 [−.117, .003] | −.254 [−.497, .016] |
| Complete | −.06858 [−.08862, −.04856] | −.11808 [−.14700, −.08775] | +.012 [−.123, .153] | −.182 [−.759, .427] |
| Known grid cell | −.46532 [−.48879, −.44261] | −.79254 [−.83595, −.75246] | −.278 [−.563, .034] | −2.215 [−3.368, −1.057] |

All six pair-loss intervals for the three supervised arms cross zero.
Even perfect knowledge of the generating parameter lowers mean pair log
loss by only 0.002215 here. The underlying binary measurements still
leave identities ambiguous. The design assumes known collection and
review laws, independent measurement errors conditional on the partition
and independent choice of reviewed pairs. Reusing comparisons as reviews,
correlated reviewers or selecting uncertain pairs would require a
different model. There is no evidence here of robustness to those
violations, larger populations or a different parameter support.

## Verification and admission

The [independent direct-product oracle](../../benchmarks/identity/general/test_learning.py)
checks all sizes two through eight under five prior parameterizations.
The [35 cases](supplements/general_learning_oracle.jsonl) have maximum
absolute error 7.82 × 10⁻¹⁴. Additional tests cover hard and noisy
measurements, contradictory reviews, changed forecast rows, aliases,
offsets, cancellation, limits and numerical refusals. Scenario weights
must be representable. A conservative lower bound rejects extreme
conditional paths. This is finite test evidence.

| Signed revision | Pinned Linux BuildBuddy run with test-result reuse disabled |
| --- | --- |
| `6b2b942` | [Missing learning interface](https://app.buildbuddy.io/invocation/0e23e823-28a2-4c7a-817f-ff6e7de5593a) |
| `0ba7843` | [2/2 Rust targets](https://app.buildbuddy.io/invocation/1e67814f-025d-42eb-98b9-23c2ea85f614) |
| `ccd0f72` | [3/3 including the direct oracle before simulation](https://app.buildbuddy.io/invocation/443345d7-3190-431f-a888-653007e861aa) |
| `c30f765` | [Missing simulation](https://app.buildbuddy.io/invocation/41ada528-347e-4935-a635-be18a1e51f59) |
| `ca955dc` | [4/4 including simulation and workspace tests](https://app.buildbuddy.io/invocation/992a9a1c-f152-4230-b1de-66c61a5cee5c) |
| `1bd9673` | [Aggregate integrity gate](https://app.buildbuddy.io/invocation/e1792f65-4efb-48a3-9cf5-d58d77a818ca) |
| `25be3f0` | [Admission regression reproduced](https://app.buildbuddy.io/invocation/c04162c2-384e-4632-975d-adedd0ddcfe3) |
| `c9191bc` | [5/5 after the fix](https://app.buildbuddy.io/invocation/ffeee62a-2910-4f60-abbe-c40a7572eb64) |

The [mathematical review](MathLearningResults.md) and [security review](SecurityLearningResults.md)
identified that a malformed forecast could be masked by a contradictory
training panel. Forecast compilation now precedes every training traversal.
Only the scenario weights change after training. The regression exercises
invalid field count, source and document. Both archived U1 reports
reproduced exactly after excluding resource, worker and timing fields.
The [manifest](supplements/manifest.json) preserves the original study
revision. For the corrected replay, use the [staging instructions](Implementation.md#reproduction-on-buildbuddy)
with revision `c9191bca73aaea8d91ac3d78f6f87139a13028f3` and targets
`//:general_learning_oracle //:general_learning //:native //:general_core //:supplement_evidence`.
All 565 tracked files matched tree `89e575c8ca39f578ed220403b971e4e5a6977aed`
along with the pinned external inputs.

Admission charges all training worlds even on contradictions. Compiler
and wire bounds remain separate. The private response is capped at
2 MiB. Reservation counters do not measure peak RSS. The original
simulation worker reported three CPUs in affinity, so no reference-runner
throughput claim is made. Cancellation is cooperative. There is no
trusted receipt, durable storage, registry change or publication path
for this experiment.
