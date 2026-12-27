# T3 preregistration — recovery of directly audited instrument rates

## Question and limits

Does the Rust calibration routine recover the uncertainty implied by its
declared two-state hierarchical model when each intermediate stage is
independently verified? This is a prior-predictive simulation under a
known data-generating process. The true rates change between repetitions.
Keep this result separate from the [fixed-parameter M4 experiment](Protocol.md),
the [set-history likelihood](SetTruthProtocol.md), transfer to other
populations, and validation of estimated identity probabilities.

Use only synthetic counts generated for T3. The audit design verifies
membership, nonmembership, initial decisions, subsequent changes and a
clean row state independently of the model. There is no estimation from
unverified observations by default. Ordinary final reports supply neither
intermediate stage outcomes nor credible trial denominators. No input
from an inferred partition, no imputed truth, no pooling across unrelated
groups and no reuse of these audits for a prediction experiment. Keep
the data-generating truth and hyperstate outside the Rust estimation
request. The binding is private and cannot issue a receipt, set a default,
promote a model or authorize a publication.

Apply the [mathematical](MathSetTruthAudit.md) and
[boundary](SecuritySetTruthAudit.md) reviews. The separate
[transfer study](SetTruthTransfer.md) draws from its own prior.
Require named records, including evidence, and forbid any count,
even null, on reports_only. Exercise a zero downstream denominator
independently of the measured repetitions.

## Frozen group and simulation

Run exactly 1,000 independent repetitions, numbered 0 through 999. Each
creates a fresh group of comparable instruments. All use field 0, epoch 0,
and degraded=false. Within a repetition draw one shared hyperstate H.
The ordered Beta shapes below are (success, failure). Draw the four
rates independently per instrument conditional on H. H has the same
prior for generation and analysis.

| H | Prior mass | Sensitivity | Specificity | Omission | Introduction |
|---|---:|---:|---:|---:|---:|
| 0 | 0.60 | (18, 4) | (22, 3) | (2, 18) | (2, 24) |
| 1 | 0.40 | (14, 6) | (17, 5) | (3, 15) | (3, 17) |

| Source | Evidence | True members M | True nonmembers U |
|---|---|---:|---:|
| 0 | Audited | 64 | 64 |
| 1 | Audited | 160 | 160 |
| 2 | Audited | 400 | 400 |
| 3 | Audited with no opportunities | 0 | 0 |
| 4 | ReportsOnly | unavailable | unavailable |

Use the pinned NumPy default_rng with SeedSequence entropy
`[20270111, 3, r, purpose]` for repetition r. For purpose 0 select state
0 if the first uniform draw is below 0.60, otherwise state 1. For each
source s in 0, 1, 2 use purpose 1+s for four scalar beta draws in the
column order above and purpose 4+s for the following four scalar binomial
draws in order. Never resample a repetition or replace a missing value.

    D = Binomial(M, sensitivity)
    R = Binomial(U, specificity)
    O = Binomial(D, omission)
    I = Binomial(R, introduction)

Send the same cohort's (members, detected, omitted, nonmembers, rejected,
introduced) = (M, D, O, U, R, I). Sources 3 and 4 consume no random
numbers. Supply six zero counts for source 3. Supply no counts for
source 4. Direct conditional sampling yields the beta-binomial law with
a retained latent truth for scoring. Drawing four unrelated denominators
would destroy the dependence between opportunities and initial decisions.

## Independent analytic reference

Perform one Rust fit per repetition, supplying both hyperstates and all
five strata in the order above. Call `licorne.general_truth_calibrate_v1`
with a JSON object containing prior and group. Supply each state as
weight and stages, with alpha and beta shapes. Each group entry supplies
source, field, epoch, degraded and evidence. The evidence kind is
`audited` with six count fields or `reports_only` alone. Enforce the
domain's zero-based source and field indices below 16 and epoch below
64. Require origin `stage_audit_v1`, abstain=true, publishable=false,
two posterior weights and five ordered arrays of four stage results.
Require status `audited` with trials, mean and variance or the status
alone for `no_trials` and `unidentified`.

In the independent SciPy calculation
construct ordered pairs (y, n) = (D, M), (R, U), (O, D), (I, R)
from the simulated counts. For state h and stage j let a,b denote its
declared shapes. Compute one log weight per state using
`scipy.special.betaln` and normalize using `logsumexp`.

    log u_h = log Pr(H=h)
              + sum over audited strata and stages
                [betaln(a+y, b+n-y) - betaln(a,b)]
    w_h = u_h / sum_g u_g

The omitted binomial coefficients are identical in both states. The
shape update and the common posterior weights already use each count
once. Never form separate hyperstate posteriors per stratum, reuse
posterior weights as a fresh prior, or condition on the simulated H.
A zero trial count contributes a factor one. ReportsOnly contributes
no likelihood. Use independent first and second raw moments for every
directly audited rate with n positive.

    A_h = a_hj + y
    B_h = b_hj + n - y
    S_h = A_h + B_h
    m = sum_h w_h A_h / S_h
    m2 = sum_h w_h A_h (A_h+1) / [S_h (S_h+1)]
    v = m2 - m²

This variance includes both within-state uncertainty and uncertainty
between states. Compare every Rust posterior weight, mean and variance
to the independent values. Require all absolute discrepancies and
normalization errors strictly below 1e-10. Check trial denominators and
status codes exactly. Refuse nonfinite numbers, nonpositive weights,
means outside (0,1), and variances outside (0, m(1−m)). The pointwise
agreement gate is distinct from statistical recovery.

For each eligible rate use the Rust hyperstate weights and the known
updated Beta shapes to compute an equal-tailed 95% interval in SciPy.
Solve the following equations separately on [0,1] with 60 bisection
steps each. Vectorized evaluation is permitted.

    sum_h w_h betainc(A_h,B_h,lower)  = 0.025
    sum_h w_h betaincc(A_h,B_h,upper) = 0.025

Use the opposing tail directly. Check both residuals with the independent
analytic weights to absolute error below 1e-10. Require strictly ordered
interior endpoints. These are intervals for the stratum's underlying
stage rate. Neither an average of component quantiles nor a normal
interval from two moments represents this mixture.

## Recovery summaries and gates

Keep all 20,000 stratum-by-stage outcomes. Source 4 must contribute
exactly 4,000 Unidentified statuses. Source 3 must contribute exactly
4,000 NoTrials statuses. Among the 12,000 planned directly audited
outcomes, count additional NoTrials whenever D or R is zero for its
downstream stage. NoTrials and Unidentified expose no point estimate,
variance or interval, even if other strata inform H. Report all three
status counts, including extra zero opportunities, and require their
sum to reconcile exactly. Missing outputs or failed calculations cannot
be omitted or scored as successes.

For each of the 12 source-by-stage parameters report the number of
direct observations of the rate across repetitions, mean simulated
truth, mean posterior estimate, mean posterior variance, mean squared
estimation error, mean interval width, coverage count and fraction,
and coverage Monte Carlo standard error sqrt(c(1−c)/k) for fraction c
and k eligible repetitions. The interval covers when lower ≤ truth ≤
upper. Across eligible repetitions define e_r = m_r − truth_r.

* Record signed mean error and absolute mean error divided by sample
  SD of the posterior means (ddof 1), following the M4 denominator.
  Because the truths vary, also report absolute mean error divided by
  sample SD of the paired errors (ddof 1). Do not use the standard
  error of the mean as the bias denominator.
* Require at least 990 directly estimable repetitions per parameter,
  coverage in [0.90, 0.98] for each, and a median standardized bias
  below 0.15 across the 12 parameters for each denominator separately.
  Use the midpoint of the two central values for an even count.
  Zero or undefined denominators are indeterminate. Retain every
  component result even when a threshold fails.
* Report the number generated in each hyperstate, mean posterior mass
  of state 1, and its mean squared error against the state-1 indicator.
  The difference between mean posterior variance and mean squared rate
  error is a descriptive check. No extra threshold is fitted to it.

The independent unit is one whole group. Rates within a group share H.
These are marginal coverage checks under the declared generating prior,
without a simultaneous confidence claim. They cannot establish
fixed-truth coverage, validity of the comparability assumptions, or
identifiability from final reports.

## Budgets and custody

Each group contains two hyperstates, five strata, four stages and at most
2,496 stage trials. Across 1,000 fits charge at most 2,496,000 stage
trials and 4,992,000 state-specific updates. Bound the inversion grid
to 12,000 intervals, two endpoints and 60 steps per endpoint, for at
most 2,880,000 scalar incomplete Beta evaluations plus 48,000 residual
evaluations. One group per request, at most 16 KiB per encoded request
and response. Use a pinned uncached BuildBuddy Linux worker with a
600-second wall budget and 4 GiB working-memory ceiling for T3. Keep
input validation and cancellation active. Emit one finite JSON line
of at most 256 KiB with protocol T3, eligible=false, abstain=true,
publication=false, fixed design identifiers, aggregate counts, errors,
timing and scientific gate outcomes. Omit individual trial records,
latent draws and all raw binding responses. Withhold an incomplete or
invalid result. No threshold, sampling or budget adjustment after scoring.
