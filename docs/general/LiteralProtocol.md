# Supplement L1 — observable prefixes and conditional estimates

Prospective supplement to the frozen [protocol](Protocol.md) on top of
3f338de. All six eligible public frames have been seen. Reuse is descriptive.
Every earlier outcome, threshold, split and veto remains in force. No model
selection, registry promotion, persisted receipt, publication or merge.

## Estimands

Separate a change in estimator on a fixed trajectory from a change of
observation law. For each of SN, Restaurant, Cora, Abt–Buy, Amazon–Google
and DBLP–ACM use the existing disjoint folds, admissible queries,
training prevalence and two-field Splink control. Freeze M-EP with λ=1,
discount zero and collapsed Gibbs, four chains, 128 warmup and 256 saved
sweeps, seed 20261228. Score *both* saved-world frequencies and two-sided
conditional estimates for the existing finite v2 and L1. Include v1 on
the same budget where available. Keep all zeros. Compare paired entity
intervals on fixed fits, Brier, log-loss, ECE and calibration slope.
Compare L1 to an otherwise identical iid redraw control with the same
two projected fields. This contrast tests the value of within-entity
dependence alone. Original v2 versus L1 changes the representation too.
Keep pre-existing public panels separate from the new estimator study.
No extrapolation to unavailable or incompletely annotated populations.

## A normalized private model for unseen literals

Input is two optional literal prefixes per row. Take exactly the first
three Unicode scalar values of each existing text field, or the whole field
if shorter. No extra case folding, segmentation or hashing. Reject longer
wire values. Even an empty supplied string differs from an absent report.
Condition on the mask as ancillary. This model cannot identify informative
missingness, source quality or cross-field dependence. It is an alternative
observation experiment alongside the typed dependency model. Never multiply
both likelihoods for the same text.

Use the training rows only. For each field f, position j=1,2,3 and scalar
or stop symbol s, count emissions up to and including the first stop, with
no stop after the third scalar. Let
\(p_{fj}(s)=(c_s+1/1112065)/(N+1)\), including the stop and excluding
surrogate code points. Set \(q_f(x)=\prod_j p_{fj}(x_j)\) over emitted
positions. Summing from the last position backwards gives unit mass.
This plug-in base assumes positional independence given survival. It can
overstate evidence for unusual scripts and common multi-character strings.
Measure novel, truncated and missing field counts without releasing literals.
The experiment conditions on fitted frequencies and uses no test labels.

Give each entity and field an independent Dirichlet random distribution
with parameter vector \(q_f\) and fixed total concentration one. Its
observed reports are iid conditional on that distribution. Integrating out
the distribution gives the [Pólya urn predictive](https://people.eecs.berkeley.edu/~jordan/sail/readings/archive/blackwell-macqueen.pdf).
For m present reports in a block, c of them equal to x, the predictive
mass is \((q_f(x)+c)/(1+m)\). Summing over x gives one. Relative to the
independent reference \(\prod q_f(x)\), the log increment is
\(\log(1+c/q_f(x))-\log(1+m)\). Missing reports add zero and change
neither count. Product over a block telescopes to the rising-factorial
Dirichlet moment, invariant under permutations. Restore the reference for
absolute evidence. This distribution describes attribute values only.
It introduces no new identity prior. The control redraws independently
from q for each observed field.

Implement a versioned opt-in private Rust input capped at 4096 training
rows and 864 roster rows, with exact and collapsed methods only. Keep the
common partition prior, canonical enumeration and Gibbs destination sampler.
Use sparse sufficient statistics and bounded work and memory preflight.
Reject unsupported combinations, numerical loss, invalid or ambiguous payloads
and cancellation. No access to storage, training receipts or external sinks.
Use a separate oracle on ≤8 rows based on direct products of rising factorials.
Check evidence, partition masses and both marginal tails to absolute error
below 1e-10. Include unseen Unicode, empty and missing values, permutations,
repeat removal and regeneration, invalid inputs and resource refusals.

## Conditional precision supplement

For each requested pair, at each endpoint update, condition on the
other assignments and retained global scenario. Sum normalized destination
mass at the other endpoint's occupied block and separately over every
other option. Both orientations estimate the same marginal at stationarity
by iterated expectation. Average them per retained sweep. Do not treat
orientations as independent samples. This is a Rao–Blackwell estimate.
No claim of a universal reduction in chain autocorrelation or variance.

Expose optional traces for at most 32 predeclared sorted query indices
on collapsed research runs only. Retain both tails and no warmup. Check
trace means against existing aggregates, paired replay with and without
monitoring, and tiny exact cases. Select 32 queries by seeded simple random
sampling without labels, first eight in sorted order critical, rest exploratory.
Check conditional traces with the existing [rank and folded diagnostics](https://arxiv.org/abs/1903.08008),
bulk and tail ESS, mean MCSE and interchain gap. Use all original cutoffs
and withhold undefined or constant components. Also retain the original
binary and structural screen, including its degeneracy veto. No substitution
for a failed gate. No inference about unmonitored queries. Archive aggregate
diagnostics and costs only on pinned remote workers.

## Binding decisions before implementation

Accept the [mathematical](MathLiteral.md) and [boundary](SecurityLiteral.md)
conditions on the initial draft. Use Python 3.13.18
`sorted(random.Random(20261228).sample(range(len(queries)), min(32,len(queries))))`
on the common ordered frame. The first eight indices after sorting are
critical. The control must recover 1/(n+1) under this M-EP and its log
evidence must be the sum of log q. Give each orientation one half of the
sweep. Keep the existing modal-rest complement to avoid cancellation,
with the mode excluded from the rest and larger tails evaluated from total
mass minus a non-modal weight. Do not retain any new traces on the ordinary
v2 interface. Treat script and display costs separately from solver budgets.
