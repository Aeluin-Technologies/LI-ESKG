# Independent D1 and L1 correction review

**Scope.** I reviewed `edd222a`, `eed286a` and `bc21cea97fff675cabe7dda94be03808ef8f8ec2`. I checked the relevant source blobs against the staged workers and read the aggregate logs. No new experiments were run for this review.

## L1 and fixed retrieval

[panels6b](https://app.buildbuddy.io/invocation/d5f97dce-271e-433e-b368-bec80e8f58d0) passed ten targets, including the native cancellation regression. Requiring a zero opposite tail removes all conditional threshold-one selections. Two Cora v2 pairs and one DBLP–ACM urn pair have a mean tail below the 53-bit uniform grid step. These counts describe averaged marginals. They cannot bound the frequency of individual sub-grid transitions.

Every urn conditional-minus-empirical Brier interval includes zero. Every corresponding log-loss interval is withheld because the empirical point is infinite. All 24 structural and binary screens remain indeterminate. The abstaining disposition stands.

The separate population-index/v1 union retains all 88 Spend and 43 Restaurant links while reducing comparisons by 69.12% and 88.19%. Both real panels meet their fixed retrieval targets. The two synthetic panels retain 349/360 and 175/180, below 98% in each case. This supplements the original retrieval results without changing their assessment.

## D1 implementation

The isolated split preserves the original 100-replicate streams. The control-2 equality mixture and control-6 row-level mixture agree with the generator. Each of the 24 distinct bijections is mapped to a distinct canonical world. Products of four independent integrated pair likelihoods are compared with the renormalized exact masses. Checks include both tails, row and column sums and pointwise conditional log-loss regret. The original 28-pair average and the 16-pair cross-source calibration sample are separate. Resampling pairs whole rosters across all four fits and recomputes ratios of means. The tests remove labels and latent truth, replace keys and exercise missing-only rosters.

One boundary caveat applies to the inherited unrestricted cross-check in `channel_oracle.enumerated`. Its absolute allclose test permits equality at 1e-10. The D1 discrepancy checks themselves reject equality. Report the logged maximum as the D1 discrepancy statistic only.

## Results and decision

[design6a](https://app.buildbuddy.io/invocation/5281f138-aaf5-44fb-9100-daf739d97ff2) passed five targets. The original 100-roster M1 gains reproduce at 12.26% and 2.64%. On 1,000 fresh rosters per scenario the D1 maximum discrepancies are 2.28 × 10⁻¹⁵ and 1.78 × 10⁻¹⁵. The table gives all-pair relative log-loss gains with paired 95% intervals on expected gains.

| Scenario | Assignment law | Expected gain | Realized gain |
|---|---|---:|---:|
| 2 | Unrestricted | 9.12% [7.44, 10.81] | 9.04% |
| 2 | Bijection | 4.37% [3.08, 5.77] | 3.04% |
| 6 | Unrestricted | 2.10% [1.73, 2.47] | 2.22% |
| 6 | Bijection | 4.14% [3.88, 4.41] | 4.70% |

The expected oracle ceilings against unrestricted v1 are 78.42% and 61.87%. They include the simulator's assignment constraint and cannot be attributed solely to channel improvements. Restricted v2 has cross-source calibration slopes of 0.990 and 0.954. Unrestricted v2 slightly worsens realized cross-source Brier in both scenarios despite improving log-loss. The 10% joint criterion remains unmet. This diagnostic supports no universal impossibility claim and no relaxation of the original gates.
