# Independent defensive implementation review of X3

**No blocking defect found for private diagnostics.** Reviewed 8499b28..a0d356f against PairConditionProtocol.md, including the Rust and Python interfaces, worker code, tests and supplied BuildBuddy aggregate JSON for the oracle and six L1 replays. No builds, tests or model executions were performed in this review. The logs alone do not authenticate the revision or establish a complete test matrix.

## Boundary and budgets

The solver validates dimensions, prior at full roster size, ordered unique upper-triangle queries and every canonical draw. It enforces both product limits, deterministic reservations, caller quotas and absolute caps before solver allocation. The independent dimension bounds keep every product within u64 and charges use checked sums. Both paths preserve repeated draws and surviving block order. The small path inherits the X1 envelope. The large path checks centered widths, reuses linear workspace and restores scenario-specific common factors before normalization. Both return independently computed positive normal tails with unit error strictly below 1e-10.

The named closed adapter retains the 16 MiB preflight and 32 MiB bounded two-pass output. Solver callbacks and Python signal checks provide cooperative cancellation. Encoding and decoding are bounded separately. Tests cover malformed and duplicate fields, resource denials, exact quotas, both paths, cancellation and repeated draws. No raw traces appear in the inspected aggregates. The private series redacts debug output. The Python consumer checks private origin, abstention, publication denial, shape and numerical bounds. Protecting the returned matrix and authenticating the roster, permissions and draw provenance remain host duties. The three-process simulation limit does not turn a solver quota or parent RSS into a whole-job memory ceiling.

## Evidence and limits

- The oracle reports 35 cases, 35,335 restriction groups, 690,045 world-query comparisons, 20 boundary controls and 10,690 placements. Maximum error was below 4e-15 and rare relative error below 9e-14. The extreme-tail input was refused. The oracle catches any ValueError there, so the aggregate confirms rejection without uniquely attributing it to a numerical failure. A typed Rust numerical-error check would strengthen attribution while keeping public errors generic.
- All six panel aggregates report reproduced frozen controls and no refusal. Both X3 sides passed on all 192 monitored pairs. The empirical estimator had 32 zero tails, the two conditional estimators had none. These are selected monitor diagnostics without exact posterior targets. All six retain indeterminate status, abstention, ineligibility and publication denial.

## Simulation

Reviewed all eight single-record X3 supplements attributed to [BuildBuddy 19cef4ea](https://app.buildbuddy.io/invocation/19cef4ea-f3c1-47f0-adeb-c297ba693f20) at a0d356f. The oracle and six panel records agree with the controls above. Every record retains abstention, ineligibility and publication denial. The study exposes aggregate statistics and worker metadata only.

- The five methods share 100 independent synthetic rosters of 12 rows, with 66 pairs each. Four chains of 1,024 retained draws yield 270,336 draw-query entries per call. Each method accounts for all 7,300 original diagnostic components. All 500 runs remain indeterminate.
- Both X3 sides passed for 32,760 of 33,000 method-pair observations, including 3,985 of 4,000 critical observations. All 66 passed in 473 runs. Each side reported 33,000 defined MCSEs and 1,650 errors exceeding twice MCSE, including 1,648 among joint passes. These are dependent diagnostics on shared rosters. They confer no confidence or convergence guarantee.
- All ten paired mean MSE contrasts reconcile with the estimator means to within 2e-20 and have 2,000 valid whole-roster resamples with negative upper interval endpoints. X3 improved on empirical MSE in all 500 comparisons and on within-sweep MSE in 498. The two regressions were both guided split. Aggregates cannot independently reconstruct draws or bootstrap replicates. The worker reference check is false throughout the study and panels. The study reports only parent usage. No production resource claim follows.

## Numerical refusal follow-up

The test-only diff a0d356f..76631d3 addresses the attribution concern above. Both 13-row projections decode and compile. Changing only the 16-field source corruption rate gives an analytical positive-tail comparison at 1e-6 and an explicit SolveError::Numeric requirement at 1e-12. The supplied [BuildBuddy follow-up](https://app.buildbuddy.io/invocation/f123049d-d35b-44c9-8006-9235674dea74) was reported passing. No solver or adapter changed. This closes the schema-versus-numerical ambiguity without broadening the public error surface. No new blocker identified.
