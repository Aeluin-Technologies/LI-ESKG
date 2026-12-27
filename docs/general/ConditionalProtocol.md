# F4 — Conditional learning of a whole reference partition

Prospective follow-up to cd17d59. Keep every [binding gate](Protocol.md),
[F3 design](FittedCopyProtocol.md), [F3 result](FittedCopyResults.md)
and existing refusal. F3 concentrated at γ=2 yet all nine calibration
slopes fell below .90. A generative model trained on the reports as
well as the partition can reward a fit to the report distribution that
is unhelpful for identity. Changing a parameter after looking at slopes
would not test that explanation. Freeze the same parameter support.
Change which feature distributions inform learning.

[Joint and conditional training](https://ai.stanford.edu/~rajatr/papers/nips03-hybrid.pdf)
and [unlabelled examples under misspecification](https://sites.poli.usp.br/p/fabio.cozman/Publications/Article/cozman-cohen-cirelo-icml2003.pdf)
motivate this distinction. Neither classification study supplies the
following partition experiment or establishes its performance.

## The estimand

Retain A, T, U, all masks, token projections, dictionary, source pooling,
order multisets, prior and channel of F3. For each of its 16 cells h
and a whole observed partition y on n records x let

    D_h(x) = mean_o product_i (θ + sum_{j<i} w_h(j,i))/(θ+i)
    N_h(x,y) = mean_o product_i a_i(y)/(θ+i)
    C_h(y | x) = N_h(x,y)/D_h(x).

Here θ=nλ for the current population. In a block's first chronological
position a_i=θ. Otherwise a_i is the sum of ratios over earlier members
of this block. Only one parent can be chosen. The chronological pointer
vectors realizing y are exactly those with every choice compatible.
All the N masses sum to D. These are ratios to a common product of root
masses. Conditional probabilities use the **ratio of two order sums**.
A uniform average of conditional probabilities over orders is incorrect.
The same indexed multiset on T and U denotes separate integrations.
D models the projected features relative to the background, conditional
on the masks. Conditioning on x does not remove selection by component
size, source heterogeneity or structural misspecification.

With π_h=1/16 and a,b in {0,1}, define the forecast weights by

    q_ab(h) ∝ π_h C_h(y_T | x_T) D_h(x_T)^a D_h(x_U)^b.

Each forecast is the partition distribution Σ_h q_ab(h) C_h(· | x_U).
All four are normalized. The ordered marginals always integrate orders
within each cell using prediction evidence even when b=0. Only
**between-cell** weights are held fixed in this case. Retain uncertainty.
No product of marginal labels, consensus between independent identities,
cross-family averaging, posterior tempering or evaluation-based choice.

| Code | T update | U parameter update |
| --- | --- | --- |
| CC | Conditional partition | Frozen |
| JC | Joint partition and reports | Frozen |
| CJ | Conditional partition | Unlabelled reports |
| JJ | Joint partition and reports | Unlabelled reports, identical to F3 joint |

CC is a conditional Bayesian model for labels given features taken as
design variables on both rosters. JJ is the original generative update.
JC and CJ are different design assumptions used as attribution controls.
They are not extra evidence for one shared generative target. At b=0
the conditional distribution at U is still a function of all U reports.
Use full log masses up to each final normalization. A cell negligible
in a training summary can become influential in a predictive update.

## A bounded native score

Implement a private Rust score of a complete partition against the F3
joint channel. Per strength return D in log space, both tails of C in
log space for the four declared λ, and the common root log mass. Use
the exact same child-major ratios as F3. Compute each row's compatible
mass a and incompatible mass b directly, including the root on exactly
one side. Except for the first row both masses are strictly positive.
Use log1p and expm1 to preserve the small tails. In each order accumulate
log compatible probability and log relative evidence. Form complement
as the event of at least one incompatible pointer. Integrate both
disjoint tails separately with relative order evidence, then normalize
in log space on the two disjoint masses. Check the log sum against
the report evidence. Preserve log probabilities even when a partition
probability is unrepresentable in ordinary binary64.
No probability flooring. Reject invalid or nonfinite evidence and
nonnegative log probabilities on rosters of size at least two.

The only accepted new private entry is general_token_partition_v1.
Require the closed F3 strength record plus a canonical partition and
one to 100 explicit order permutations with multiplicities. Apply the
same preflight and resource ceilings as F3 to the **whole** call.
Validate the new frame before channel fitting and poll cancellation
through all phases. Limit added work per call by 256 m n² + 65536
and added scratch by 64 m n + 65536 bytes for m orders. Include these
in the checked reservation and report charges. Use an 8 KiB result
ceiling. Echo strength, n, m, origin private_token_partition_v1, positive
training class counts and exact budgets used. Deny publication and
require abstention. No supplied coefficients, IDs, direct matrix, receipt,
trusted approval, registry default or persistence path. Arithmetic
refusal is separate from malformed input or authority failure.
The host owns independent provenance, authorization and fencing.
Keep the scored labels, features, order choices, individual tails
and cell tables private. Publish only bounded panel aggregates.

## Verification before scoring panels

* Test Rust and wire limits, exact work and byte boundaries, type,
  frame, authorization flag and origin checks, cancellation, invalid
  and duplicate order indices, valid repeated permutations, canonical
  labels, no comparable fields, rare reports, extreme log tails and
  rejection of undeclared alternatives.
* Enumerate pointer vectors on 2–8 rows in both training designs,
  every strength and λ, with repeated and reversed orders. Use
  independent F3 event masses and explicit grouping in original
  coordinates. Compare log evidence and both native log tails for
  nontrivial, singleton and single-block partitions. Check all mixed
  partition probabilities, both pair tails, parameter updates, and
  held-out complete partition scores with direct sums. Include different
  T and U sizes. Check that the wrong average of ratios is detectable,
  and that unlabelled updating can recover a cell from tiny mass.
  Absolute errors below 1e-10. No panel calculation until this passes.
* Verify that held-out labels enter only frame validation and scoring
  **after** computing predictions. Check disjoint component sampling,
  freeze both previous and new rosters, and fail closed on changed
  controls even on a numerical refusal.

## Frozen public comparison

Run the nine exact F3 frames. On each cross-file dataset also exclude
every component of the F3 additional panel. Shuffle remaining global
component IDs in first appearance order using CPython 3.13 Random(20270107).
Stop at the first whole component that does not fit 512 records.
Shuffle the sorted retained row indices with Random(20270108). Validate
closure, full component membership and exclusion from every earlier
roster within the study. Use stream 300 plus the F3 dataset index.
Keep the same training A and T as F3. Never reroll. Record shortages,
numerical refusal and undefined metrics. The three further samples
are fresh in this comparison. Past catalogue work used the same
sources. They do not establish three more domains or independent fits.

Use F3's existing channels and order recurrences once, with its strict
F2 control. Also evaluate four native calls on T to recompute the
training normalizers and four on U for the post-prediction score only.
Thus at most 17 channel calls per panel and the same 1,700 prediction
recurrences as F3. Retain F3 application array restrictions and log
weight policy. Verify agreement with T labelled and U unlabelled
log likelihoods and JJ with F3 marginal tails to below 1e-10. Recheck
the frozen F3 scores, sample frames and intervals on all nine prior
panels. Control failures invalidate the experiment. No authority
failures classified as numerical refusals.

Report parameter means and deviations, mass on the upper γ boundary,
effective cell counts, total variation in parameter weights, both
probability tails and between-cell variance summaries. For each of
the four arms score the held-out whole partition via negative log
conditional probability per row. This is a joint outcome for the
roster conditional on the published partition assumptions. Report
descriptively without resampling pairs or pretending it has 512
independent contributions. Sensitivity to same-file assumptions and
the collection design remains. Never use these scores for model selection.

For all admissible queries retain ECE, slope, reliability, average
precision, risk–coverage and both proper scores. With the F3 bootstrap
(2,000 paired fixed-model entity draws), report CC−JJ, JC−JJ, CC−CJ,
CC−JC, CJ−JJ, the difference (CC−JC)−(CJ−JJ), and CC versus fixed,
full-training F2, Splink and prevalence including the 2% and 5% margins.
Require all comparisons, no filtering. Positive differences mean more
loss. Intervals are pointwise. No claim about simultaneous domain
coverage, independent calibration, MCMC convergence, risk approval or
a preferred model. No changes to Splink, Amarth, GOL or Galadril.

## Binding clarifications following independent review

The following amendment supersedes the requirement of two explicit
strictly negative binary64 log probabilities. It leaves the law unchanged.
A partition with 256 pairs among 512 uninformative rows and λ=16 has
log probability below −2,300. Its complementary log probability rounds
to zero in binary64. Encode both tails as the log of the smaller mass
(log_minor) and its side (partition_is_minor), with the other defined
symbolically as 1−exp(log_minor). On an exact tie mark the partition as the minor side.
For log masses l and r compute d=|l−r| and
log_minor=−d−log1p(exp(−d)). The larger log is
−log1p(exp(−d)). Never subtract a log normalizer from a nearly equal
dominant log. Check finite log_minor ≤ −log(2) and retain the side.
The conditional log within an order is a sum of −log1p(b/a) terms.
Use log1p(−exp(x)) when x < −log(2) and log(−expm1(x)) otherwise
for the opposite side. All orders have positive root and parent terms.

For reductions only, a dominant log with log_minor below −700 may
be omitted, with count and absolute bound 2 exp(−700) per term.
Keep the full finite minor logs. In native order reductions the Rust
math library can round negligible additions below representable
precision. Audit final symbolic conversions for training and held-out
scoring separately. Use the same scaled max and tracked omissions
as F3 for cell reductions. Form both score sums from the **original**
log weights plus each log tail before any exponentiation. Normalize
the two summed tails by log difference and log1p. A cell can become
material through evaluation y alone. Include an explicit test. For a
dominant partition with log_minor below −700, return log loss per row
on the log scale as log_minor−log n (absolute approximation error
≤2 exp(−700) before roundoff), with the linear field absent and a
flag. Never use a zero observed loss in this case. Include both signs
of a log-odds magnitude above 1,000 in arithmetic tests.

Report pair-tail means, maximum unit error, mean and maximum
between-cell variance and number above 0.01 per arm, plus total
variation of parameter mass for all six unordered arm comparisons.
Use the same paired draws in the interaction as in its two constituent
contrasts. Do not apply the F3 factorization check to conditional fits.
The three previous additional samples and original development frames
retain their original streams. Scoring U uses an isolated second call
after forecasts, never their weights or fitting inputs. Public output
contains no report or partition log likelihood per cell. Keep a fixed
grid order and verify literal strength, origin, exact charges, sizes,
counts, prior λ, positivity and negotiated flags before using results.

Adopt the remaining checks of the [mathematical](MathConditional.md)
and [defensive](SecurityConditional.md) reviews, including the two
neutral 512-row examples. A positive interaction means the conditional
minus joint training effect is larger with U weights frozen. Feature
likelihood checks use relative logs and verify the corresponding
absolute root totals separately. CC margin contrasts subtract 1.02
or 1.05 times the control on each paired draw.
