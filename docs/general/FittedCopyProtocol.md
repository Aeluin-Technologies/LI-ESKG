# F3 — Can labelled training populations calibrate the copying model?

Prospective experiment after 2869a5f. Keep [all gates](Protocol.md),
including the two M1 comparisons, all historical controls and mandatory
abstention. [F2](TokenResults.md) improved product losses but its
joint slopes exceeded 1.10 on all six development panels. Two possible
causes are imperfect distortion strengths and the prior's expected
number of entities. Vary them separately and together in a finite
hierarchy. Never choose a model, parameter or subset by evaluation loss.

The [F2 law](TokenProtocol.md) and [F1 order design](ForestProtocol.md)
apply with two changes below. Following the predictive integration
principle in [Hoeting et al.](https://sites.stat.washington.edu/www/research/online/hoeting1999.pdf),
integrate only comparable alternatives on the same support and probability
scale. This is inference over parameters of one normalized copying law.
It does not mix Splink, sampled fits or different projection alphabets.
No causal interpretation, source transport, general posterior or
scientific promotion is intended.

## Independent training roles

For each of the six frozen L1 panels preserve its original training
and test units, two-field projection, masks, sources, universe, order
design and query order. Apply the same closure requirements and source
assumptions as F2. Reject incomplete or contradictory partitions.
Using only the training partition, take the contiguous component labels
in first appearance order, shuffle their unique range once with CPython
3.13 Random(20270104) and assign the first floor(K/2) groups to the
dictionary A, the rest to a second labelled training population T.
Preserve original within-fold row order. No stratification on outcomes,
reroll, selected subset or validation fitting. Keep every refusal.
Require at least two rows per fold and both complete training pair
classes on A. T can include singletons and missing fields. Verify exact
coverage and no shared entities between A and T. Treat the independent
sampling of complete training and prediction populations given their
fixed sizes and common parameters as a working assumption. Splitting
by components can change size distributions. This is not a random
sample of rows from an arbitrary target population.

Fit the F2 token background B and joint tilt V only on A. Count training
pairs on its original admissible frame. These counts define a proxy
with pooling and cell smoothing, not independent samples. Keep this
dictionary fixed in all four primary comparisons. Use T to update
two scalar parameters jointly via the probability of its **whole
labelled partition and reports**, with no duplicated pair evidence.
Neither the vocabulary nor proxy tables are refit from T or test data.
Uncertainty in B and V, source heterogeneity and informative missingness
remain outside this comparison. The host must authorize the entire input
and authenticate training provenance, independent populations and masks.

## Model and marginalization

On every roster of size n the prior uses the existing M-EP(λ,0)
parameterization with θ=nλ. Keep λ common across T and prediction,
recomputing θ at the respective sizes. A root draws from B. A nonroot
draws from the conditional density B(x) wγ(h,x), given the one parent
h and the child's presence mask R. The F2 categories, including
incomparable fields, are unchanged. Define

    wγ(h,x) = V(c(h,x))^γ / Zγ(h,R)
    Zγ(h,R) = E_{X drawn from B given R}[V(c(h,X))^γ].

Take the power **before** the two field contractions, using the original
F2 event masses and all possible reports at that parent. Never power
the old normalized ratios without computing a new normalizer. This is
a change of the generative distortion distribution. No tempering of
the posterior or sum of pair energies. For a fixed history the integral
of the conditional density is one. Conditional on the order every
row chooses one root with weight θ or exactly one previous parent with
unit weight. Its report depends on this choice. This normalizes the
full sequential process. Condition on ancillary masks and pool sources.

Use independent uniform probabilities over γ in (0.5, 1, 1.5, 2) and
λ in (0.25, 1, 4, 16) where free. Four comparisons, all frozen.

| Name | γ | λ |
| --- | --- | --- |
| fixed | 1 | 1 |
| distortion | free | 1 |
| cardinality | 1 | free |
| joint | free | free |

Use the same multiset of 100 equiprobable order hypotheses from F1 for
each roster size, independently integrated in T and prediction. A common
seed fixes the supports only. Do not couple the two random order choices.

Let i count predecessors in an order o. For the labelled roster T
write a_i=θ if no earlier member of the same block exists, and
a_i=Σ wγ(j,i) over all earlier members of that block otherwise.
No later root can belong to the same entity. Summing all compatible
parent assignments gives the joint probability of labels as a partition
and reports relative to the product of root masses,

    L_T(γ,λ,o) = ∏ a_i/(θ+i).

Each block has a unique earliest member. Parent choices within each
block cannot form a cycle and all lead to that member. No ordering
or factorial correction for arbitrary entity names. With labels absent,
sum over every previous parent instead, on the full prediction roster U,

    L_U(γ,λ,o) = ∏ (θ+Σ_{j<i} wγ(j,i))/(θ+i).

Write ℓ_T and ℓ_U for the averages of these positive products over
their own order sets. Prior probabilities π update to training weights
proportional to πℓ_T. At prediction, the posterior weights of (γ,λ,o)
are proportional to πℓ_T L_U(γ,λ,o)/100. This uses only the new
unlabelled reports. No reuse of an evaluation partition. Conditional
on a cell, compute both probability tails separately with the F1
recurrence on wγ/λ with root weight n. Restore original coordinates
before averaging. Include the input-independent prior denominators
in likelihoods. Absolute training log probability and predictive log
evidence add their respective log B products to

    log Σ πℓ_T   and   log Σ πℓ_T ℓ_U − log Σ πℓ_T.

No test statistic changes the grid. Report training and prediction
parameter means and standard deviations, concentration and variance of
conditional link probabilities across parameters after integrating
orders. Use centered squared differences. Keep maximum and mean
between-parameter variance and counts above 0.01. Also report
concentration of joint order and parameter weights. No intervals from
a finite grid are claimed to have repeated-sampling coverage.

## Implementation and verification

Keep general_token_v1 and F2 behavior unchanged. Rust supplies only
the four fixed strengths of the normalized joint channel via a separate
private general_token_strength_v1 entry. Use F2's closed typed
request with a required literal strength tag replacing arm, the same
resource bounds, named object, cancellation, private result and no
authority. No caller-supplied weights, raw identifiers, trusted receipt,
persistence, release or change to the registry default. Python handles
the bounded scientific reference using NumPy and SciPy. One roster
and one (γ,λ,order) recurrence at a time. At most 512 rows, 130,816
unique upper triangle queries, 16 parameter cells and 100 orders.
At most 17 order sweeps per prediction design (16 cells and one F2
reference, each with 100 orders). Reuse cell results across the four
comparisons. No production dense matrix. Limit private application
arrays to 512 MiB by design, exclusive of the interpreter, native
solvers, source acquisition and existing bootstrap. No per-record
outputs, posterior tables, identifiers, private diagnostics or
verbatim exceptions may leave the worker. Only bounded aggregates.

Compute products and averages in log space. Check all log masses
and both positive probability tails for every parameter and order.
Do not exponentiate absolute report evidence. Keep finite log
weights even where exponentiation of negligible relative contributions
rounds to zero. Count these cases explicitly. Use log-sum-exp or
rescaled accumulation with a stated error bound for ignored terms,
and require representable positive normal final tails with unit error
strictly below 1e-10. No clipping, epsilon repair, dropping a panel
or assigning a zero likelihood to a finite parameter. Refuse invalid
shapes, nonfinite values, invalid masks, budgets or annotations.

Before any panel calculation run the following checks on pinned Linux
BuildBuddy with test-result reuse disabled.

* Check all four strengths and masks under both A designs with the
  independent rational F2 event masses and independent exponentiation.
  Test γ=1 against F2, neutral reports, omissions of Z, rare positive
  reports, cancellation, malformed and excessive requests.
* Enumerate every pointer vector and every canonical partition on
  2–8 rows for all 16 cells under multiple orders including repetition.
  Compare conditional and mixed partition masses, labelled and unlabelled
  likelihoods, order normalization, parameter weights, both restored
  tails and between-parameter variance. Include distinct training
  and prediction sizes, a nontrivial training partition, and a neutral
  reference. Absolute error strictly below 1e-10. Check unit totals,
  reindexing and stability over large log differences.
* Test entity-disjoint folds, coverage, no access to prediction labels
  for fitting, repeated controls, insufficient support and refusal paths.

## Evaluation frames and comparisons

Require reproduction of each frozen F2 joint, Splink and prevalence
control on the six development panels, with their original training
population and paired bootstrap stream. The additional fixed arm
isolates the effect of using a smaller dictionary. Also include three
new 512-row-maximum cross-file rosters from Abt–Buy, Amazon–Google and
DBLP–ACM. Reconstruct the frozen train and test splits, remove **every**
component touching either, permute remaining component IDs in original
first-appearance order with Random(20270105), take the longest prefix
of complete components fitting 512 rows, then shuffle the sorted
retained row indices with Random(20270106). Verify no component overlap
and full direct-link closure. Keep the same original training set
including its A and T split and all three original comparison methods.
The extra panels are disjoint from the frozen fits and development
panels within each dataset. Earlier retrieval work saw these sources.
They do not supply three new domains, external replication or evidence
of independence across tasks.

Use all admissible queries including noncandidates, original evaluation
metrics and 2,000 paired entity resamples conditional on the fitted
models, with stream 100 plus the original domain index (200 plus that
index on additional panels). Report all proper scores, slopes, ECE,
reliability bins, average precision and risk–coverage. Estimate paired
Brier and log-loss differences of each parameter update vs fixed,
joint vs each single update, fixed vs F2, joint vs full-training F2,
Splink and prevalence, including 2% and 5% margins for all three.
Keep all target failures, undefined slopes and refusals. No model
selection, no automatic decisions, no upgrade to simultaneous four-domain
noninferiority or the false-merge risk requirement. Preserve the
earlier MCMC vetoes. No change to providers, Amarth, GOL or Galadril.

## Frozen clarifications after independent review

Adopt the [mathematical](MathFittedCopy.md) and [boundary](SecurityFittedCopy.md)
conditions before coding. Specifically, each labelled likelihood is
θ^K / ∏(θ+i) times a factor depending only on γ and order. The joint
training posterior must be the outer product of the two single updates,
including after order averaging. Verify this and both marginal identities
on every roster to strictly below 1e-10. The count K is fixed by
splitting components, so learning λ from that count at fixed n is a
working pseudo-experiment without selection correction. The unlabelled
prediction roster can recouple the parameters. Free versus fixed includes
that update. It cannot isolate training alone.

Use private_token_strength_v1 with literal tag echo. Enforce at most
four A→T and four A→U calls and one full-training F2 control, each with
the F2 ceilings, 16 × 100 labelled likelihoods and 17 × 100 prediction
recurrences per panel. Verify the frozen frame, source, pair and support
counts. Any authority, provenance or control failure invalidates a run.
Record insufficient support and numerical refusals separately on each
panel, without releasing data or replacing a panel.

With H=(130832/4)², H⁻¹ ≤ V ≤ H and H⁻⁴ ≤ wγ ≤ H⁴. A direct parent
and a root bound the conditional tails below by
min(H⁻⁴,nλ)/(nλ+(n−1)H⁴). Keep finite log likelihoods even for negligible
cells. Normalize separately within orders, parameters and arms and
reincorporate U before exponentiating prediction weights. For F3 only,
count relative weights more than 700 below a local maximum, use zero
only for those terms in scaled finite sums and bound their omitted mass
by m exp(−700) per m-term normalization. Count separately positive
products rounded or flushed below the smallest normal float in weighted
tail and variance reductions, each bounded by that smallest normal.
Allow for renormalization and range in accumulated omission bounds.
These are absolute omission bounds only. F2 retains strict rejection.
Keep the independent sampling caveats and all historical checks.
