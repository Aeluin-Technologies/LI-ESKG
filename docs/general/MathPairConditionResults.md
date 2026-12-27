# Independent X3 implementation and oracle review

**Scope and disposition.** I reviewed 8499b28..a0d356f, the amended protocol and the available BuildBuddy aggregate JSON for general_pair_oracle and six panel targets. No blocking mathematical defect for the private study. This section excludes the pending synthetic comparison. I did not run code or inspect raw traces.

**Calculation.** Both routes keep the roster size fixed, drop empty blocks and process surviving blocks by first remaining occurrence. The five updates use the old states in the correct dependency order. For k survivors the final sums count k+1 linked and k²+k+1 separated placements, including exactly one pair of fresh singletons. The larger route computes separate state maxima for all four block factors and restores each removed log factor before pooling scenarios. Both tails are evaluated directly.

The correction at dd28887 is justified. Given m=n−2 survivors with sizes s and fixed θ=n/2, the second arrival follows the first into an existing block with combined numerator Σs(s+1), or into a new block with numerator θ. Thus link and separation numerators are θ+m+Σs² and θ²+2θm+m²−Σs² over (θ+m)(θ+m+1). The old 1/(θ+1) averages over survivor partitions and cannot generally serve as a conditional oracle.

**Oracle and refusals.** The independent product calculation groups full worlds after integrating scenarios. It verifies restriction invariance, both tails, weighted means and total variance. The aggregate reports 35 cases, 690,045 world-query combinations, 35,335 restriction groups and 10,690 placements across 20 neutral and informative checks at n=12 and 13. Maximum absolute error was 4.00e−15 and relative error on rare representable tails was 8.99e−14 or less. The 16-field contradictory fixture implies a factor of order 10⁻³⁸⁴ and must fail. Its Python check accepts any ValueError. A same-shape positive control or a native Numeric assertion would strengthen attribution. Panel refusals likewise cannot identify a specific arithmetic cause from this exception alone.

The small route retains the X1 envelope. The larger route caps the sum of centered widths at 131,072. Final tails must be positive normal numbers at most one with sum error strictly below 1e−10. Intermediate log-sum-exp can discard negligible summands. These checks do not certify every floating-point result. Input dimensions, canonical worlds, sorted pairs, joint ceilings, budget and liveness are checked before releasing a complete series.

**Diagnostics and panels.** The screen retains both sides, the eight critical thresholds, the chain-range veto and the near-constant half-chain veto. Failure counters can overlap. Twice-MCSE exceedances use side-specific defined denominators and a separate joint-pass subset. The simulation code pairs errors against X1 before shared roster resampling and keeps label-based scores separate. Processing times cover the integration call and its wire, excluding trace diagnostics.

All six available panel aggregates reproduce the frozen all-query controls and report no X3 refusal. Both sides passed on the 192 monitored pairs. Empirical estimates had 32 zero tails across those monitors, versus zero for either conditional estimator. Maximum absolute link discrepancy between conditional estimators was 0.000187 or less. Agreement on these monitors cannot establish posterior accuracy, representative calibration or convergence. Each original screen remains indeterminate and publication remains denied.

## Final X3 evidence and typed refusal

**Disposition.** I reviewed all eight aggregate snapshots from the [a0d356f study](https://app.buildbuddy.io/invocation/19cef4ea-f3c1-47f0-adeb-c297ba693f20). The six panel and oracle summaries agree with the previously reviewed figures. The [76631d3 follow-up](https://app.buildbuddy.io/invocation/f123049d-d35b-44c9-8006-9235674dea74) closes the refusal attribution issue. Both 13-row, 16-field fixtures decode and compile. For eleven surviving singleton blocks under DP(1), the placement multipliers are 23 and 133. The representable control checks relative error with per-field mismatch mass 10⁻¹⁸. The second fixture uses 10⁻²⁴ and requires the typed Numeric error. No remaining blocker for private reporting.

**Simulation.** The 100 fresh rosters have scenario counts 11, 26, 37 and 26. Each method uses the same 6,600 pairs, including 1,621 realized links. The table gives mean squared error against exact posterior probabilities in units of 10⁻⁶. The last column gives the pointwise paired 95% interval for two-endpoint minus within-sweep MSE in the same units.

| Kernel | Empirical | Within-sweep | Two-endpoint | Paired interval |
|---|---:|---:|---:|---:|
| Auxiliary | 40.880 | 14.366 | 3.816 | [−12.392, −8.906] |
| Partial | 38.118 | 12.676 | 3.187 | [−11.363, −7.966] |
| Collapsed | 41.396 | 14.107 | 4.636 | [−11.293, −7.786] |
| Uniform split | 35.091 | 9.904 | 2.619 | [−8.304, −6.324] |
| Guided split | 35.330 | 8.919 | 2.388 | [−7.932, −5.389] |

All ten contrasts reconcile with the arm means to within 1.4e−20 and each uses 2,000 valid shared roster resamples. Two-endpoint MSE improved against empirical in 500 of 500 method-roster comparisons and against within-sweep in 498, worsening twice under guided split. No estimator lost a tail. The five methods share the same 100 independent rosters. Realized scores need not follow posterior MSE. For example, auxiliary within-sweep log loss was 0.396847 versus 0.397083 for two-endpoint and 0.397335 for exact predictions.

**Diagnostic denominators.** Both sides passed on 32,760 of 33,000 method-pair observations, including 3,985 of 4,000 critical observations. All 66 passed in 473 of 500 runs. Each side had 33,000 defined mean MCSEs and 1,650 twice-MCSE exceedances, including 1,648 among the 32,760 joint passes. These complementary sides are dependent. Constant transformed components account for failures despite no unresolved half-chain or gap veto. All original screens remain indeterminate.

The added integration and wire time was 7.63–9.69 times the corresponding sampler call time, summed across rosters by method. The worker did not verify the reference hardware profile. This is a fixed-draw comparison without equal-time efficiency, calibrated coverage, convergence or deployment claims. I inspected aggregate accounting only and did not regenerate traces or bootstrap draws.
