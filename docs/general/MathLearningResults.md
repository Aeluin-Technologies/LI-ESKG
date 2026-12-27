# Independent U1 mathematical implementation review

**Scope and disposition.** I reviewed `14f41b9..ca955dc3e9d16ccc9a9c4828bb2aab7ebc4c7096`, the [oracle](https://app.buildbuddy.io/invocation/443345d7-3190-431f-a888-653007e861aa), the [simulation run](https://app.buildbuddy.io/invocation/992a9a1c-f152-4230-b1de-66c61a5cee5c) and both supplied JSON snapshots. The principal learning, design and direct oracle source blobs matched the staged run. Both snapshots match its aggregate records. I did not rerun inference or reconstruct intervals from raw draws. The mathematical comparison on valid inputs is supported. One admission issue prevents full protocol sign-off on this revision.

**Required correction.** In `general/learning.rs:290–319`, reservation checks the number of forecast rows, but schema-dependent validation of forecast field counts, source and document indices occurs only after training enumeration. A malformed forecast can therefore consume the training traversal or be masked by a training contradiction. Validate forecast shape against the shared schema and all scenarios before the first training world. Test that malformed forecast input is rejected before an infeasible review can take precedence. Keep forecast values out of the training likelihood. This limitation does not change the recorded valid simulations.

## Law and checks

Each panel uses its actual size. The prior denominator includes every canonical partition, including worlds eliminated by deterministic reviews. Bernoulli factors are conditional on fixed pair choice. Supported worlds integrate trajectories once per block. The training scenario prior enters once after accumulating panel log evidences. Common offsets return only in absolute evidence. Prediction integrates the learned mixture before normalizing across unreviewed forecast worlds. The 35 direct-product cases through eight rows and five prior parameterizations report maximum error 7.82 × 10⁻¹⁴. Further controls cover hard-review equivalence, contradictions, aliases, permutation, forecast isolation, numerical refusals, cancellation and aggregate budgets. Reserved ranges are conservative and finite fixtures do not establish universal precision.

## Simulation and paired inference

The four grid counts are 142, 263, 264 and 331. Each replicate uses one shared scenario, twelve independent four-row training rosters and one six-row forecast. The noisy and verified arms use the same randomly chosen pair in each training roster. All arms score the same 15 forecast pairs. The 2,000 multinomial resamples use a single common matrix of whole-replicate counts for all four losses. Each interval is pointwise.

| Arm | Mean true mass | Parameter Brier | Parameter log-loss | Pair Brier | Pair log-loss |
|---|---:|---:|---:|---:|---:|
| Prior | .2689 | .73220 | 1.34746 | .114430 | .378499 |
| Unlabelled | .5274 | .46532 | .79254 | .114289 | .377447 |
| Noisy pair | .5351 | .45461 | .77753 | .114277 | .377378 |
| Verified pair | .5521 | .43594 | .75031 | .114231 | .377194 |
| Complete | .6051 | .39674 | .67446 | .114301 | .377266 |
| Known scenario | 1 | 0 | 0 | .114011 | .375233 |

All three reviewed arms have lower parameter losses than unlabelled learning with both paired intervals below zero. For complete reviews, parameter log-loss changes by −.11808 [−.14700, −.08775]. All six corresponding pair-loss intervals include zero. Complete-review pair log-loss changes by −.000182 [−.000759, .000427]. Even the known scenario improves forecast log-loss by only .002215 on average. No pairwise ranking of review policies follows.

Forecast ECE spans .00518–.00635 and slopes .9025–.9167 across the six arms. The four learned arms' tie-inclusive 95% sets carry mean mass .9850–.9862 with inclusion .981–.987. These are discrete prior-predictive checks. They assume the correct grid, known error mechanisms, independent complete populations and independent review errors. They cannot establish fixed-parameter coverage, robust transfer or production eligibility. Retain abstention and publication denial.

## Follow-up at c9191bc

**Admission issue resolved.** The [red regression](https://app.buildbuddy.io/invocation/c04162c2-384e-4632-975d-adedd0ddcfe3) failed at the expected invalid-forecast assertion. The corrected code compiles both laws before training enumeration. Invalid field counts, sources and document indices take precedence over contradictory reviews. Valid forecasts retain the infeasibility error for that training fixture. Training uses its own law and updates only the validated scenario weights in the forecast law.

The changed Rust and gate source blobs matched the [five passing targets](https://app.buildbuddy.io/invocation/ffeee62a-2910-4f60-abbe-c40a7572eb64). Comparing run9a with fix9a, the oracle JSON was identical and only `seconds`, `worker` and `usage` changed in the simulation. All scientific outputs, including paired intervals, were unchanged. The gate checks archived ca955dc results and interval signs for this fixed design. It does not independently reconstruct bootstrap draws. No remaining blocker for U1 within the reviewed scope.
