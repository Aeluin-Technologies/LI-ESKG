# U1 — Learning with uncertain training partitions

Prospective protocol at 14f41b9. Private, opt-in and separate from
the [verified groups](../../crates/li-core/src/dependence/fit.rs) route.
The question is how much information about a shared parameter survives
when group membership is unavailable or measured with error. Keep all
[previous gates](Protocol.md). No registry, production or journal change.

## Conditional independence assumptions

Consider independent experiments conditional on a common finite parameter
T. Each training roster is a separately collected complete population
of two to eight observations. The prediction roster is another complete
experiment. No entity is shared between experiments. This is a declared
sampling assumption. Never use retrieval components, arbitrary slices or
arrival batches of one population as independent experiments. A host must
verify disjointness, source comparability, review provenance and permission
over every input. An anonymous projection cannot verify these facts.

Use one typed training projection with one to four global scenarios.
Share its classes, trajectories, source parameters conditional on T,
measurement and missingness laws, schema, prior family and hyperparameters
across rosters. Document parameters must coincide across scenarios. No
latent document effect is transferred. Source and clock indices are fixed
covariates. The selected registered partition prior is evaluated at the
actual roster size in each experiment, including the M-EP concentration.
No interactions are discovered or tuned from labels in this study.

Optional adjudications come from a separate binary measurement process.
Each has a prespecified local pair, a yes or no report and fixed yes
probabilities for same and distinct entities, in parts per million.
Require 0 ≤ false positive < sensitivity ≤ 1 and at most one observation
per pair. Deterministic checks have sensitivity one and false positive
rate zero. Allow pairs to share endpoints only under conditionally
independent measurement errors **given the true partition**. The design
is fixed independently of outcomes. Missing reviews contribute one.
Reusing row features to generate reviews, shared reviewer errors, dependent
decisions or informative selection would invalidate this experiment.
No raw pairwise score, inferred identity or retrieval signal is a review.

## Exact update

For each roster r and parameter t let p_r be the normalized prior over
canonical partitions. Let H_r(z) multiply observed Bernoulli outcome
masses given z. Let L_rt(z) be the existing typed v2 integrated observation
mass at fixed t, one trajectory sum per entity, with true row offsets.
Define

\[
 E_{rt}=\sum_z p_r(z) H_r(z)L_{rt}(z),\qquad
 w'_t=\frac{w_t\prod_r E_{rt}}{\sum_u w_u\prod_r E_{ru}}.
\]

Sum the prior denominator over **all** partitions before any review.
This scores the joint event of measurements and adjudications. Preserve
structural zeros for impossible responses and reject inconsistent reports
with no supported world. A complete deterministic partition multiplies the
verified-group likelihood by its normalized prior mass, constant in t.
One scenario is drawn for all experiments, not separately for each group.
Do not update its prior more than once. Treat aliases as unresolved even
when they have different labels. Report training weights, conditional
training log evidences and marginal log evidence, without extrapolating
outside the supplied grid.

For an unreviewed prediction experiment s, use the same projection with
only the new rows and the updated weights. Ordinary exact inference gives
the prediction law proportional to p_s(z) Σ_t w'_t L_st(z), integrating
parameters before normalization. Return its log evidence conditional on
training, canonical masses and both marginal tails for the requested
pairs. Do not mix individually normalized posteriors using training
weights alone. No prediction value or outcome enters training.

## Boundaries and tests

New Rust application function in li-inference, a separate strict PyO3
research binding and the existing typed compiler and enumerator. No new
dependencies or persistence, receipt, decision, publisher or model defaults.
Accept 1–64 explicit experiments covering all training rows exactly once
in order, at most 512 rows, 28 sorted unique reviews per experiment and
2–8 holdout rows with sorted unique queries. Use one supplied work and
memory allowance, aggregate the training and prediction reservations
before inference. Charge all worlds even on contradictions. Keep compilation
and the bounded wire separately capped as on existing research routes.
Reject malformed shapes before enumeration, cancellation at phase and
world boundaries, unrepresentable positive mass, nonfinite evidence and
unsupported numerical contrasts. Center by row offsets before comparisons,
use stable log-sums and restore offsets only for absolute scores.
Private response body ≤2 MiB. No ambient privileges or trusted outputs.

Use independent direct products through n=8, all five existing
parameterizations, partial and complete hard reviews, weak and absent
reviews, source variation, missing values, multiple training rosters,
permutations, common offsets, evidence denominators and both tails.
Require absolute error below 1e-10. Check no leakage from altered forecast
rows, no learning on indistinguishable scenarios, equivalence to known
groups, contradictory labels, unknown fields, duplicates, nonfinite or
excessive requests, work and memory limits and cancellation. Run the
oracle on pinned Linux BuildBuddy before evaluating the new simulation.
Never reuse test results.

## Simulation

Generate 1,000 independent replicates. CPython 3.13.18 Random streams
seeded by the unsigned big-endian SHA-256 of UTF-8
"20261231/U1/{replicate}/{purpose}", zero-based decimal indices without
padding. Use purposes parameter, training, review, prediction. Draw T once
per replicate, then 12 independent four-row training experiments and one
six-row forecast. M-EP(1,0) everywhere, using prior birth weight n and
unit weight per earlier row. Alternate sources 0,1. The entity state is
two binary attributes with uniform first bit and equality probability q.
Each row has independent shared quality failure with probability b.
The ordered grid (q,b) = (.55,.05), (.55,.45), (.90,.05), (.90,.45)
has prior (.15,.25,.25,.35). Good field redraw probabilities are (.05,.10)
and (.20,.25) respectively for the two sources. Bad probabilities are
(1+good)/2. Redraw uniformly. Both sources use independent MCAR masks
with absent probabilities .05 and .10 by field. No document variation,
clock changes or weak signals derived from measured attributes.

Compare the following fixed fits with matched observations and priors.

* Prior only without training.
* Unlabelled training rosters.
* One uniform random pair per training roster with an independent review
  of sensitivity .85 and false positive probability .15.
* The same one pair per training roster verified without error.
* Every training pair verified without error.
* Known generating parameter as a separate oracle.

Report training posterior mass on the generating scenario, multiclass
Brier, negative log mass, and equal-weight forecast-pair Brier, log-loss,
ECE, slope, average precision and risk–coverage. Report paired 95%
percentile intervals on changes from unlabelled learning with 2,000
whole-replicate resamples using NumPy default_rng(20261231). The
independent unit is the complete experiment including shared parameter
and training data. No pair independence claim. Check the 95% highest-mass
set with ties included, its posterior mass and empirical inclusion.
This discrete prior-predictive diagnostic does not establish fixed-parameter
coverage or replace H2. Report all replicates and no ranking from an
isolated point difference. Aggregate output only. No automatic decision,
scientific promotion or publication.

## Binding clarifications before implementation

Adopt the [math](MathLearning.md) and [boundary](SecurityLearning.md)
conditions on the initial draft. Sum the squared errors over all four
scenario probabilities. Use the binary Brier for forecast pairs. Report
arm minus unlabelled for all four losses using the same resampled rows.
Include the entire boundary tie in the highest-mass set. Give the
information oracle a point mass on the true grid cell. Keep unobserved
calibration cells empty. Use sorted (left, right) review order starting at
zero. Evidence is conditional on the independent choice of reviewed pairs.
No timing comparison across arms. A failure invalidates the run.
