# Independent I1 mathematical review

**Scope and verdict.** I reviewed 374c0b8..53c7fa3fba25127a884561bdda008d3ddd46767b and the six run15a aggregate reports. No inference was rerun. The finite-law reference and small studies are sound for a private diagnostic. All three indexed comparisons are blocked at this revision.

**Law.** The reserved zero-discount birth rate matches Rust Rates at the full size. The sampler preserves the compiled trajectory masses and shared scenario, integrates rates with compensated sums and restores the common offset once after normalizing the centered mixture. Decreasing each rate by a positive slack increases the tangent exponent by slack dotted with x. The acceptance log correctly removes this term. Conditional on acceptance, seating with concentration θπ_h and uniform copying of a previous row in h implements the conditional table law. The two positive pair tails integrate seating and row assignments, including co-trajectory separation. The contrast guard, rare-choice refinement and rejection of unresolved values address the prospective concerns. Independence is a real-arithmetic property under independent inputs, subject here to PRNG and finite-precision limitations.

**Oracle.** Fourteen controls through n=8 cover 349,504 scenario-indexed allocations and 10,588 enumerated partitions across both priors. Maximum discrepancy was 3.20e−14 rounded up in log evidence. The log bound differed by at most 3.56e−15 and both pair tails by at most 8.89e−16. Enumeration checks the allocation identity against X1 and exhaustive worlds. The sampled score check verifies scores at retained worlds, without proving their frequencies.

**Matched simulation.** All six methods completed 100 rosters per prior. Direct simulation accepted 409,600 draws from 5,003,654 consumed proposals for DP and 409,600 from 966,034 for M-EP. The negative binomial calculation excludes unused batch entries. No exhaustion or missing check occurred. All 27,000 checks were above 0.05/27,000. Every conditional Hoeffding bound saturated at one, so this component has limited sensitivity.

Direct mean squared error against exact pair probabilities was 4.679e−5 empirical and 2.461e−6 conditional for DP, 1.689e−5 and 1.274e−7 for M-EP. The five paired population-bootstrap intervals for direct minus comparator conditional MSE were entirely negative under each prior. The empirical intervals were negative for DP and all crossed zero for M-EP. These pointwise comparisons include distinct conditioning schemes and unequal computational work. Both complementary tails enter one roster mean. All 1,200 method-roster diagnostic outcomes remain indeterminate. Constant components of binary diagnostics can veto even independent draws.

**Scale blocker.** The direct runs at 504, 864 and 4,096 rows consumed 49,849, 49,477 and 50,925 proposals respectively. Each retained 4,096 draws with indeterminate diagnostics. All three indexed arms returned solver failure and no paired differences. independent_scale.py passes 10¹² work units, exceeding the indexed Budget::valid ceiling of 10¹¹ enforced in large.rs. The five small MCMC methods instead use general.rs and accept 10¹². Restore the original indexed scale budget, retain the direct reservation separately and verify all three comparisons before interpreting differences or times. Cumulative process RSS and CPU are not independent per-arm measurements. No calibration, deployment or general throughput conclusion follows.

## Follow-up at c2555fd8214e348a8a054b0c90d80fe0d4d0c43d

**Static correction.** The indexed comparator now requests its original 10¹¹ limit. The direct computation retains 10¹² and the scale output reports both budgets. The adapter independently recomputes solver reservations from dimensions and checks roster and scenario counts. Interrupts during Gamma generation propagate as cancellation. Unexpected adapter or comparator refusals abort the comparison. The only counted recoverable refusals are direct exhaustion and numerical failure. No model, estimator, seed, stopping rule or diagnostic threshold changed.

**run15b evidence.** Excluding timing and worker accounting, the oracle and both small-study aggregates equal run15a, as do the direct-arm scale results. Both arms completed at each scale on verified reference workers. Values below are observed wall seconds including shared setup and maximum absolute link discrepancies across the 16 indexed queries.

| Rows | Direct | Indexed | Conditional gap | Empirical gap |
| ---: | ---: | ---: | ---: | ---: |
| 504 | 4.85 | 8.38 | 0.00022386 | 0.00415039 |
| 864 | 7.60 | 15.32 | 0.00011319 | 0.00390625 |
| 4096 | 49.98 | 87.55 | 0.00002276 | 0.00219727 |

The indexed admission blocker is resolved. All six scale diagnostics remain indeterminate. At 4,096 rows each arm has 16 constant diagnostic components. Pair gaps measure agreement without a large exact oracle. This single fixed execution order and the unequal reservations preclude a general performance claim.
