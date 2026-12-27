# What can verified training groups identify?

The [H2 reference](supplements/general_recovery_extension.jsonl) meets
the pointwise recovery criteria at one prespecified synthetic mechanism.
No latent attribute, error flag or validation outcome entered the fit.
This result depends on five disjoint training collections, the orientation
of the error channels and three comparable sources. The references run
only in the private Python qualification harness. No changes were made to
Rust training or to the production selection policy.

## Evidence

[H1](RecoveryProtocol.md) used 1,000 replicates with 2,048 independent
entities per collection. A first [missing-module test](https://app.buildbuddy.io/invocation/a0adac38-bd41-493a-9590-23193922e390)
failed before implementation. Both [H1 targets](https://app.buildbuddy.io/invocation/feaf2f6c-1b15-4f20-aca0-e6f8a7f144f4)
passed on `9c149e1`. Eight replicates yielded fewer than 8,192
admissible draws. [H1](supplements/general_recovery.jsonl) remains
indeterminate with all scientific summaries withheld.

The [separately reviewed replication](RecoveryExtension.md) used a fresh
stream root for every purpose and permitted up to sixteen blocks from a
continuous proposal stream. Seven first blocks were short. All 1,000
replicates reached the required count within four blocks, 1,009 blocks
in total. The first 8,192 valid draws per replicate enter the estimates.
Running H1 again reproduced all scientific output, including its refusal.
Because both the seed and allowance changed, H2 cannot estimate a causal
effect of the extra budget on recovery.

| Estimand | Truth | Mean estimate | Coverage | Mean interval width | Absolute standardized bias |
|---|---:|---:|---:|---:|---:|
| Source 0 sign error | .100 | .10022 | 94.6% | .05429 | .01653 |
| Source 1 sign error | .150 | .14938 | 95.5% | .04767 | .05333 |
| Source 2 sign error | .200 | .20014 | 94.3% | .04148 | .01340 |
| Latent field equality | .850 | .84982 | 94.5% | .08154 | .00855 |
| Shared-error mixture weight | .450 | .45863 | 96.4% | .59599 | .06253 |

Median standardized bias is .01653 against the .15 limit. Every coverage
lies in the 90–98% window. The common-error weight is weakly determined
even in this favorable design. Its largest absolute half-sample difference
is .01239 for the mean and .03889 for the upper endpoint. With source 2
absent from training, two different parameter settings yield the same
three observable agreement laws. Identification requires the full design.

## Predictions on separate entities

The average total variation distance for the complete 16-cell distribution
is .04294 from the generating law and .05223 from independent validation
frequencies. Distances for the two within-source tables against validation
are .01577 and .02157. Individual field margins are balanced by construction
and provide little information about joint fit.

| Forecast for one binary permutation per replicate | Brier | Log-loss |
|---|---:|---:|
| Integrate shared parameters | .155416 | .463744 |
| Plug in posterior means | .155503 | .464179 |
| Known generator | .155274 | .462032 |

These are descriptive scores for matching two entities across two files.
The small difference between estimated forecasts does not establish a
benefit on another population. This experiment supplies no real-world
calibration, no improvement to the M1 correlated-error result and no
basis for materialization.

## Reproduction and review

Use the [BuildBuddy procedure](Implementation.md) on
`4c80cb08f46d840a6c462b51dde37e467bd43065` for `//:general_recovery_tests`,
`//:general_recovery` and `//:general_recovery_extension`.
[All three targets](https://app.buildbuddy.io/invocation/21ffd624-e8dc-46c4-8b35-745ec9b38ead)
ran without test-result reuse. The staged tree matched all 525 tracked
files. The tests compare the integrated report law with independent
enumeration, check all 256 ordered assignment inputs, enforce finite
errors strictly below 1e-10, and check draw order and refusal at the cap.
The unverified worker topology precludes a reference timing claim.

[H1 and H2 manifest](supplements/manifest.json) ·
[Mathematical review](MathRecoveryExtension.md) ·
[Boundary review](SecurityRecoveryExtension.md)
