# Source reliability from direct audits

**Calibration requires verified intermediate outcomes.** A checked
report reveals the product of sensitivity and retention for members,
and combines failed rejection with later introduction for nonmembers.
Many stage rates predict the same final reports. Fitting four free
numbers to those reports cannot distinguish the mechanisms.

## Using the audit contract

Supply a comparable group to
[`li_core::truth::calibration::calibrate`](../../crates/li-core/src/truth/calibration.rs).
The host verifies true membership, intermediate outcomes, period,
field, instrument, quality regime and audit sampling. The separate
[private Python adapter](../../python/src/stage_audit.rs) accepts
`licorne.general_truth_calibrate_v1(request)`. Both JSON strings
are limited to 16 KiB in UTF-8. Use named objects throughout. See the
[executable fixture](../../benchmarks/identity/general/test_truth_calibration.py).

| Rate | Numerator | Denominator |
|---|---|---|
| Sensitivity | Initially detected | True members |
| Specificity | Initially rejected | True nonmembers |
| Omission | Subsequently lost | Initially detected members |
| Introduction | Subsequently added | Correctly rejected nonmembers |

Qualify each group before sharing information. The code accepts
up to four candidate shared hyperstates with integer beta shapes.
A local rate has a beta posterior conditional on the hyperstate.
The group likelihood updates the hyperstate weights once, using the
appropriate denominator for each step. The output includes both
within-state and between-state uncertainty. A directly measured
stage returns `audited`, trial count, mean and variance.
`no_trials` and `unidentified` return no numerical rate. Use explicit
alternative scenarios when the assumptions are uncertain. A result
carries neither authentication of cohort membership nor publication
authority.

## Recovery under the generating prior

The [recovery design](SetTruthRecovery.md) simulates 1,000 independent
groups. Each contains three audited instruments, one without eligible
opportunities and one supplying final reports alone. The [aggregate
record](supplements/general_truth_recovery.jsonl) reconciles all 20,000
outcomes. There are 12,000 estimates, 4,000 with no trials and 4,000
unidentified. The maximum difference from independent log-beta and
moment calculations, normalization and interval checks is 3.90 × 10⁻¹³.

| Opportunities per branch | Sensitivity coverage | Specificity | Omission | Introduction |
|---|---:|---:|---:|---:|
| 64 | 94.3% | 94.6% | 94.9% | 94.4% |
| 160 | 96.3% | 94.8% | 93.7% | 95.0% |
| 400 | 94.8% | 95.2% | 94.5% | 94.3% |

Median absolute bias was 0.00899 in units of replicate estimate SD
and 0.03500 in units of paired-error SD. All twelve marginal coverage
checks pass. Intervals use direct inversion of both mixture tails.
This is prior-predictive coverage under a known comparable group.
Fixed-rate coverage, realism of the prior and the quality of an
external verification process remain open.

## Transfer across entities, sources and time

The [separate transfer design](SetTruthTransfer.md) uses its own
equal hyperprior and distinct random streams. Each simulated world
provides a fresh clean audit and a six-row test population disjoint
by entity, instrument and period. Both arms use the same test
observations, candidate histories, exact partition solver and losses.
The only change is the prior weight of each shared scenario on the
test roster. Unknown local rates are replaced by conditional means.
This drops dependence induced by uncertain rates shared between
options or rows. Exact summation of the 203 partitions per solve
retains that approximation.

The [paired results](supplements/general_truth_transfer.jsonl) use
1,000 independent panel means for the 15,000 pairs. For disagreement,
150 unmeasured anchors contribute no trial. All 191 checked empty
sets remain among the 850 measurements. There were no impossible
realized outcomes. Differences are transfer minus baseline.
Negative differences favor transfer.

| Endpoint | Positives / trials | Brier change [95%] | Log-loss change [95%] |
|---|---:|---:|---:|
| Same entity | 2,120 / 15,000 | −0.000402 [−0.000752, −0.000053] | −0.001786 [−0.003160, −0.000413] |
| Multiple now | 474 / 1,000 | −0.006509 [−0.010884, −0.002134] | −0.016104 [−0.027157, −0.005050] |
| Changed | 495 / 1,000 | +0.000836 [−0.003187, +0.004858] | +0.000282 [−0.010181, +0.010744] |
| Disagrees | 476 / 850 | −0.006702 [−0.013235, −0.000169] | −0.017490 [−0.032908, −0.002072] |

Mean link Brier went from 0.118908 to 0.118506 and log loss from
0.397670 to 0.395884. Both change intervals for temporal evolution
include zero. Intervals are descriptive, unadjusted and paired by
independent simulated panel. Neither experiment demonstrates real
transportability, identity calibration or improvement against Splink.
Every result abstains.

## Evidence

The [seven-target BuildBuddy run](https://app.buildbuddy.io/invocation/d02e21e7-8f17-498f-a51c-8062ee9147b5)
used signed revision `fa99de1a2e7e9119d614be93a4bec5617a7fb1ab`,
tree `e51b9f650f66acc4a2a9998661817d4a6ef47499`.
Follow the [reproduction guide](Implementation.md#reproduction-on-buildbuddy)
on that revision using `//:general_truth_{recovery,transfer,calibration_tests,recovery_tests,transfer_tests,oracle,tests}`.
The [binding checks](https://app.buildbuddy.io/invocation/159bf09c-757b-433e-a64e-09bb404c83a8)
and [archive gate](https://app.buildbuddy.io/invocation/696f3f0e-2111-4b9a-8012-b6b9da9738d2)
are separate. See the [mathematical review](MathSetTruthAuditResults.md)
and [boundary review](SecuritySetTruthAuditResults.md).
