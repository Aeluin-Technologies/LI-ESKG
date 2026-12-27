# F3 — A labelled update makes the copying model overconfident

**Retain abstention.** The joint update increases point Brier loss on all
nine panels against each of the smaller fixed dictionary, full-training
F2 and Splink. The joint calibration slope ranges from 0.582 to 0.852.
Every ECE is below 0.03. A low average calibration error can co-exist
with an excessive spread of log odds on these sparse frames.

The [prospective design](FittedCopyProtocol.md) was signed in abca7fc,
after [mathematical](MathFittedCopy.md) and [boundary](SecurityFittedCopy.md)
review. See the [mathematical findings](MathFittedCopyResults.md) and
[implementation review](SecurityFittedCopyResults.md). The design keeps
the same copying process and its root distribution within each comparison.
It integrates the joint observation tilt exponent γ and the partition
concentration per observation λ. Both training and prediction use 100
fixed order hypotheses, summed independently. **This is a negative
qualification result.** It does not change any profile or invalidate
other likelihoods, priors or ways of learning from training populations.

## What was measured

A and T are the disjoint dictionary and labelled parameter folds.
The table reports rows / reference units. The additional panels exclude
every original component touching either frozen split. They reuse both
training folds, the edition of the data and the field projection.
Cross-file units assume the published links are complete with no
additional within-file identities. The estimated effects are conditional
on these assumptions. There are 637,269 admissible queries and 1,559
reference links. They are dependent within rosters.

| Panel | A | T | Evaluation | Queries | Links |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spend | 127 / 118 | 140 / 118 | 504 / 449 | 126,756 | 88 |
| Cora | 184 / 46 | 166 / 47 | 165 / 89 | 13,530 | 169 |
| Restaurant | 157 / 145 | 153 / 146 | 504 / 461 | 126,756 | 43 |
| Abt–Buy | 254 / 126 | 258 / 127 | 511 / 254 | 65,280 | 257 |
| Amazon–Google | 260 / 188 | 252 / 188 | 512 / 374 | 54,300 | 138 |
| DBLP–ACM | 252 / 139 | 259 / 139 | 512 / 284 | 65,095 | 228 |
| Abt–Buy additional | 254 / 126 | 258 / 127 | 512 / 252 | 65,520 | 260 |
| Amazon–Google additional | 260 / 188 | 252 / 188 | 512 / 366 | 55,132 | 146 |
| DBLP–ACM additional | 252 / 139 | 259 / 139 | 511 / 281 | 64,900 | 230 |

### Calibration slopes by intervention

F2 fits the entire original training roster. Fixed uses A with both
parameters equal to one. The next two columns free only the named
parameter. Joint frees both. All four A-based fits use identical features.
The full versus reduced dictionary comparison changes its composition as
well as its size.

| Panel | F2 | Fixed | γ free | λ free | Joint | Joint ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spend | 1.344 | 1.547 | .852 | 1.547 | .852 | .00319 |
| Cora | 1.238 | 1.078 | .561 | 1.096 | .582 | .01770 |
| Restaurant | 1.390 | 1.661 | .839 | 1.717 | .826 | .00075 |
| Abt–Buy | 1.203 | 1.267 | .701 | 1.436 | .761 | .01447 |
| Amazon–Google | 1.312 | 1.397 | .661 | 1.397 | .707 | .00764 |
| DBLP–ACM | 1.349 | 1.467 | .789 | 1.529 | .795 | .00620 |
| Abt–Buy additional | 1.220 | 1.322 | .679 | 1.487 | .708 | .01253 |
| Amazon–Google additional | 1.216 | 1.331 | .699 | 1.332 | .743 | .00750 |
| DBLP–ACM additional | 1.157 | 1.319 | .778 | 1.368 | .801 | .00650 |

Freeing γ alone produces higher point losses on **both** scores than
fixed on all nine panels. Its slopes fall below .90 in every case.
The λ-only slope stays above 1.10 except on Cora. On Restaurant,
λ alone reduces both losses relative to fixed with both paired intervals
below zero. Adding γ reverses the Brier advantage. Against γ alone the
joint update improves both losses on Restaurant and worsens both on
the other eight panels. All those last paired intervals exclude zero.
These observations separate the two interventions in this model.
They do not justify selecting one by evaluation score.

### Joint minus fixed, in thousandths of loss

Each entry is a point difference followed by a 95% percentile interval
from 2,000 paired entity resamples. Lower favors the joint update. All
resamples were valid for each score and contrast. Intervals condition
on the fits and exclude refitting variation. No multiplicity adjustment.

| Panel | Brier × 1,000 | Log-loss × 1,000 |
| --- | ---: | ---: |
| Spend | .493 [.317, .717] | 1.672 [.844, 2.827] |
| Cora | 1.794 [−.008, 6.396] | 18.891 [5.080, 48.725] |
| Restaurant | .247 [.078, .527] | −.623 [−1.213, .355] |
| Abt–Buy | 2.172 [1.397, 3.358] | 13.637 [10.570, 18.608] |
| Amazon–Google | 1.278 [.656, 2.159] | 8.807 [5.723, 13.210] |
| DBLP–ACM | 1.495 [1.049, 2.132] | 5.988 [4.212, 8.392] |
| Abt–Buy additional | 2.475 [1.572, 3.580] | 13.829 [10.529, 17.783] |
| Amazon–Google additional | 1.427 [.892, 2.061] | 8.036 [6.009, 10.408] |
| DBLP–ACM additional | 1.752 [1.064, 2.737] | 6.556 [4.116, 9.885] |

Against Splink the only lower joint point log-loss is on additional
Amazon–Google, with difference −.758 [−3.279, 2.045] in thousandths.
The corresponding Brier difference is .748 [.156, 1.457]. The Brier
interval against 1.05 times Splink is strictly positive on eight panels.
Cora is inconclusive on this criterion. Against 1.05 times full-training
F2 there are also eight strictly positive Brier intervals. The
[aggregates](supplements/manifest.json) include all seven sets of
scores, reliability bins, risk–coverage, average precision, 15 paired
contrasts and both 2% and 5% margins. These comparisons cannot qualify
the four-domain gate. The original simulation and MCMC vetoes remain.

## How concentration can be misleading

For every T, the mean of γ exceeds 1.99999 on a grid capped at 2.
In the joint comparison this also holds after the unlabelled update.
Over the 16 parameter cells the largest predictive inverse sum of squared
weights is 1.000006 rounded up. The largest estimated between-cell
variance of a link probability is below 3 × 10⁻⁷. The corresponding
effective count over the 1,600 order and parameter combinations ranges
from about 1 to 2.84. Effective counts describe concentration on
this finite support. They have no MCMC interpretation.

The labelled likelihood factorizes across γ and λ. The largest discrepancy
against the product and marginal checks was below 9.13 × 10⁻¹⁶.
At fixed training size, only the number of labelled blocks informs λ,
and the component split sets that number. The independent population
assumption omits this selection. Unlabelled reports may recouple γ and
λ. On Spend the joint mean of λ shifts from 3.998 to about 1 and on
Restaurant from 15.545 to about 4. The intervention includes that
predictive update. It cannot isolate the effect of T alone.

Concentration on the boundary alongside poor calibration is consistent
with misspecification. The likelihood rewards predicting the reports
and their labelled groups. It need not minimize pairwise predictive
loss under misspecification. Uncertainty over the dictionary, selection
process, source differences, informative masks and order support is
outside the estimated parameter variance. Tiny reported deviations are
also subject to floating-point resolution. There is no basis here for
extending the grid, choosing an intermediate exponent from the observed
slopes or interpreting a near-unit weight as confidence in a match.

## Numerical and boundary checks

The [independent small-problem run](https://app.buildbuddy.io/invocation/84ab5200-ad11-4a3b-a152-6cab81efa86d)
preceded the panels. The [oracle](supplements/general_fitted_oracle.jsonl)
uses rational event probabilities, decimal powers, explicit parent vectors
and double sums over the two independent order supports. It exercises
32 mask and design checks, 224 cell cases, 4,452,672 forest instances,
517,344 partition entries and 56 mixtures. Counts include repetitions.
The largest discrepancy was 3.20 × 10⁻¹⁴ on the rare-field relative
check. Absolute errors for mixed partition probabilities, normalized
channel mass and pair tails were below 4.45 × 10⁻¹⁶.

Finite relative log likelihoods enter prediction even if the corresponding
training weights vanish in a display. No absolute root product is formed.
Across the nine panels 111 scaled weights and 69,795 positive weighted
products in tail, joint-weight and link-variance reductions were omitted.
The latter counter excludes products in the scalar parameter moment
and concentration summaries. All cells and orders were evaluated and
both final tails were positive and normal. The largest raw per-panel
budget E = count_weights exp(−700) + count_products 2⁻¹⁰²²
was below 2.67 × 10⁻³⁰³. This is a conservative budget on lost terms,
not the total numerical error.

For a scaled sum with maximum term one, dropping mass d ≤ E and
renormalizing changes an expectation of range R by at most R d.
The log of the sum changes by at most −log(1−d) ≤ 2d. Two separate
order means can therefore perturb a predictive cell log weight by
at most 4E. After normalization the resulting weight ratios are
within exp(±8E), hence the change in mass for any event is below
10E when E is positive. Add E for the cell weight cutoff. Conditional
tail averages lose at most 2E from order omissions and subnormal
products, and the final reduction another E. A safe per-tail absolute
omission allowance is 16E. A translated scalar bounded in [0,R] has
variance perturbation at most 3R² times the distributional change
and standard deviation perturbation at most its square root. For link
variance the cell probabilities also move by at most 2E, contributing
at most 8E through the first and second moments. With the final
weighted-product allowance, 64E covers the link-variance omissions.
For E = 0 there is no tracked omission. These bounds isolate truncation
in exact arithmetic. They exclude roundoff, loss of relative precision
in tiny summaries, scalar moment products, reciprocal concentrations
and the sensitivity of log-loss or fitted calibration slopes.

Every successful panel used four dictionary-to-T calls, four
dictionary-to-prediction calls and one full-training F2 control.
The private Rust request carries a literal strength, a closed training
design and bounded projections. The Python worker checks the echoed
strength, private origin, counts, charges and denial of authority.
The host must authenticate every input and authorize the entire roster.
Individual results are confidential. No receipt, journal, automatic
identity, publication path or default change is provided.

At 512 observations, 16 reduced cell tail pairs need 33,488,896 bytes.
A single 512² float64 buffer occupies 2 MiB. The two channel matrices,
lower triangle copies, ordering scratch, recurrence, triangular indices
and normalization checks fit conservatively in 40 such buffers.
Allow another 20 two-tail vectors for the four arms, controls, variance,
indexing and temporary products, plus 32 MiB for masks, order and
parameter arrays. This stays below 512 MiB of application arrays,
excluding the interpreter, native workspaces, acquisition and existing
bootstrap. No order-by-query cube is retained. The maximum work
corresponds to 1,600 labelled likelihoods and 1,700 prediction recurrences,
up to 151,668,070,400 recurrence terms. This dense computation is confined
to the bounded research worker.

## Reproduction and correction

[First study](https://app.buildbuddy.io/invocation/3d4548b2-fab5-4ac7-83cf-50c5d67aef4e)
at 2fa7dc5 passed all 16 targets. Independent review identified a
classification problem. An arithmetic failure of a control could be
reported as a numerical refusal of the study. A [regression test](https://app.buildbuddy.io/invocation/bb95b604-1310-4f6d-9f48-f2826fa6ade5)
failed at 0481f2f. Only the F3 grid may now report numerical refusal.
Even then the available historical controls must pass. F3 Rust
numerical errors propagate separately from malformed inputs, cancellation
and budget failures. A provenance or control mismatch invalidates the run.

[Corrected study](https://app.buildbuddy.io/invocation/eb5efd3c-4273-4be4-b239-126866262f19)
passed 16/16 at `5b6ebfccf3fb21d614bdc229e27eff86022cb950`.
All 659 tracked files matched tree `9ccd2dcc925bb8582a9abe93a02a8e0a2785e7aa`
in content and mode. The 177 GOL inputs and one Galadril schema matched
their pins. All ten aggregate reports reproduced the earlier run exactly
over 7,412 numerical comparisons after excluding timing, worker and
resource metadata. No panel refused. Worker evaluation took 4.44–64.53
seconds with maximum process RSS 478,164 KiB on ordinary pinned workers.
These times exclude environment setup. The eight-CPU scale profile
was not certified for this experiment.

Follow the [archive and BuildBuddy instructions](Implementation.md)
with the corrected commit, test-result reuse disabled, 16 jobs and
these targets.

```text
//:general_fitted_oracle //:general_fitted_tests //:general_token_tests
//:general_token_wire //:general_token_oracle //:general_forest_tests //:native
//:fitted_sn //:fitted_cora //:fitted_restaurant
//:fitted_abt_buy //:fitted_amazon_google //:fitted_dblp_acm
//:fitted_new_abt_buy //:fitted_new_amazon_google //:fitted_new_dblp_acm
```

On the delivery revision `//:supplement_evidence` also verifies the
aggregates against the source manifest, the original panels, independent
folds, denominators, refusal status, loss directions and abstention.
