# X1 — Distinguishing inference error from decision search error

Prospective extension of [the frozen protocol](Protocol.md) on 4b37504.
The question is how much posterior risk comes from a finite set of
candidate **actions**, and how much comes from selecting within that set
using a finite MCMC run. Observation retrieval is not restricted.
Keep every earlier screen, including the veto for constant components.
No promotion or publication. This experiment supplies a reference after
the previous eight-row limit. Never partition a larger roster to meet it.

## Exact reference on complete populations of two through twelve

Adapt [subset convolution](https://arxiv.org/abs/1310.1034) to the current
exchangeable registry. Use the existing typed observation compiler.
For scenario t and nonempty B let b_t(B) be its integrated trajectory
mass times the product of existing join rates for sizes 1 through |B|−1.
Center emissions by the shared row offsets. Let V(k) multiply the first
k birth rates. Evaluate all rates once at the original roster size n,
including for M-EP and Kolchin. Never evaluate a new prior at a subset
size. Let U denote the full roster.

Use F_t(empty,0)=1 and zero for impossible counts. For nonempty S sum
b_t(B) F_t(S minus B,k−1) over subsets B of S containing its least row.
The anchor counts unordered partitions once. At the root multiply by
V(k) and scenario weight w_t. Sum to obtain Z, retaining normalized
count and scenario distributions. Repeat without observations or
scenario weights for Z_prior. The observation log probability is
log Z − log Z_prior plus the row offsets.

The posterior probability that B is one whole block is

\[
 m(B)=Z^{-1}\sum_t w_t b_t(B)
       \sum_{r=0}^{n-|B|}V(r+1)F_t(U\setminus B,r).
\]

A marked block is already distinguished. No multiplicity factor applies.
Check unit total per row and total block mass against expected count.
For each i<j sum separately over B containing i with and without j.
Check both tails and their sum. Keep positive mass representable or
refuse. The count recursion costs O(T n 3^n) after block preparation,
with one scenario workspace reused and no materialized joint worlds.

## Decision risk

For a candidate action block A and a random whole block B, write
a=|A|, b=|B|, c=|A intersection B|. Add the following terms over all
B with c positive, weighted by m(B), then over A.

* False merges and false splits contribute c(a−c) and c(b−c) divided
  by n(n−1). Sum for symmetric Binder, or use explicit positive costs
  for asymmetric Binder, equivalent here to weighted correlation clustering.
* [Variation of information](https://arxiv.org/abs/1505.03339) contributes
  c(log(a/c)+log(b/c))/(n log n). This uses the distribution of whole
  blocks. Pair probabilities alone need not determine expected VI.

Tabulate these nonnegative costs directly in O(4^n) time without storing
the intersection matrix. For each of the three losses use the same anchored
recursion with addition of costs and minimization over B, retaining the two
smallest costs for distinct partitions including multiplicities. Report
the minimum and runner-up. A gap at most 1e-12 is a numerical tie.
No action labels are returned. Score up to 512 supplied canonical action
partitions under the same posterior. A posterior mixture need not
factor for MAP. Keep MAP on its original route with no X1 MAP claim.

## Boundaries

Add a separate private Rust reference and a closed Python research path
`general_subset_v1`. Accept one typed projection, a registered selection,
a bounded list of actions, both costs and work and byte allowances.
Use the same validated finite prior types and dimensions. No untyped
matrices, guides, custom kernels or candidate evidence. Return the three
optimum pairs and three costs per action, log evidence, both tails for
all pairs in lexical order, count and scenario masses and reservations.
Reject noncanonical labels, unbounded fields, unsupported rates, invalid
dimensions and costs outside [0.001,1000]. No response over 256 KiB,
publication, receipt, journal, default change or external authority.
Inputs and returned statistics are confidential. Require the host to
authorize the entire experiment and fence later use.

Apply separate existing compiler and wire limits. Reserve all solver
phases before exponentiation and enumeration, at most 10^12 work units
and 512 MiB. Check liveness before and after each phase, during subset
loops and inside long traversals. Never return partial results. A
conservative envelope on centered path weights, trajectory and scenario
priors, join and birth factors must protect every positive intermediate
and normalized tail. Reject structural support or arithmetic outside this
envelope. Document analytical bounds and test refusal.

## Oracle before sampling

Use the existing exhaustive route through eight rows under all five
settings in methods.PRIORS. Compare both pair tails, log evidence, count
mass, scenario posterior, exact loss minima and runner-up including ties
and supplied scores with strict absolute error below 1e-10. Include an
independent probability-scale oracle using explicit products, masks,
shared row quality and heterogeneous sources. Check label symmetry,
roster permutations, common row offsets, contradictory input shapes,
closed wire, cancellation and both budgets. At twelve observations
verify an uninformative projection under all five settings by an
independent sum over integer block size profiles, including multiplicity.
Require the oracle to pass on pinned Linux BuildBuddy before evaluating
the following new simulation.

## Paired experiment

Generate 100 independent complete twelve-row populations. For each
zero-based index use CPython 3.13.18 Random seeded by the unsigned
big-endian SHA-256 of UTF-8 "20270101/X1/{index}/population" without
padding. Use a separate "/sampler" suffix in place of "/population"
and the first eight digest bytes as the common unsigned sampler seed.
One global parameter (q,b) has grid (.50,.05), (.50,.30), (.90,.05),
(.90,.30) with probabilities (.15,.25,.25,.35). M-EP(.25,0) births
have weight three and each earlier row has unit weight. Each entity
draws a uniform first field on four values and copies it with probability
q or independently draws the second field uniformly. Class is the
first field. Alternate sources 0 and 1. Good field redraw rates are
(.05,.10) and (.15,.20) respectively. With probability b a row instead
uses rates (1+good)/2 jointly. Redraw uniformly. Independent MCAR absence
probabilities are .05 and .10 by field. No document, time or training
variation. Use this same typed mixture for all methods. No evaluation
label or generating cell reaches the solver.

Use all 66 queries. Guide only on equal present first field. The first
eight queries in lexical order are critical. Four chains, 512 warmup,
1,024 retained per chain, identical work and memory limits at their
maxima for auxiliary, partial, collapsed, uniform and guided split
methods. Compare exactly the existing schedules. Apply the full frozen
diagnostic gate to all 66 empirical indicators, count, largest block,
target and all four scenario indicators, with the conditional gap as
well. No reclassification of a failed run. Retain every replicate.

For each method record absolute pair errors for empirical and conditional
estimates, count and scenario total variation, maximum chain gaps,
diagnostic failures, and empirical zero tails with their exact reference.
Score the exact predictions against all realized pairs. Preserve infinite
empirical losses. For each loss (asymmetric costs 2,1) reconstruct the
existing search set of both extremes and 64 evenly spaced draws. Let R
be posterior risk under X1. Report the nonnegative decomposition

\[
 R(\hat a)-\min R =
 (\min_{a\in C}R(a)-\min R)
 + (R(\hat a)-\min_{a\in C}R(a)).
\]

The first term measures restricted search conditional on the sampled set.
The second measures finite-sample selection within it. These are dependent,
not independent effects. Report the first on all replicates and both
on unique sampled choices, retaining tie and denominator counts. No
forced choice on ties. Compare to exact risk under the assumed law,
separate from realized labels. Use pointwise 95% percentile intervals
from 2,000 shared whole-population resamples via NumPy default_rng(20270101).
Do not bootstrap pairs as independent. Report all methods without a
winner claim. Write only aggregate outputs. A numerical inconsistency,
missing run or incomplete accounting invalidates the study.

## Binding clarifications before implementation

Adopt the [math review](MathSubset.md) and [boundary review](SecuritySubset.md).
For n at most twelve require the sum of n times the maximum absolute log
rate (including every used birth and join), the largest negative scenario
log weight, n times the largest negative trajectory log prior and the sum
of the worst per-row centered emission contrasts to be at most 280. Apply
this after typed compilation and before the solver exponentiates anything.
Every centered path is then between exp(−280) and exp(280). Trajectory
and scenario mixtures have unit total weight up to the compiler tolerance.
Even the sum over all partitions is below exp(297) because Bell(12) is
4,213,597. A positive normalized path exceeds exp(−578). The smallest
positive off-diagonal loss factor exceeds exp(−13), leaving room for
binary64 normal arithmetic. Use compensation and explicit checks.
The bounds are conservative. Keep absolute offsets separate.

Use one through n for count probabilities, and the original scenario
order. Use positive costs 2 for a false merge and 1 for a false split.
Candidate labels are restricted-growth strings. Duplicate submissions
are permitted and scored in input order. The minimization counts distinct
partitions including equal costs. Use the fixed sampler search set,
deduplicated per method. If the sampled action ties, omit only its
selection and total regret. In bootstrap resamples recompute the unique
choice denominator, omit zero denominators and withhold the interval
if fewer than 1,900 draws are valid. Resample indices as a common
multinomial count matrix. Report pointwise intervals on mean regrets
and mean absolute pair errors. Report pooled realized pair scores,
including empirical infinite losses, separately. No inference of
method superiority. Every MCMC run is certain to be indeterminate
under the original screen because the most common scenario indicator
has a constant inclusive upper transform. Measure errors anyway.
The assumed law is known by construction. The empirical comparison
cannot establish calibration in new domains or justify deployment.

Random call order is one weighted choices call, then for row i one
randrange(3+i), with values below three giving a birth. On birth draw
randrange(4), then random for copying, then randrange(4) only on redraw.
Otherwise use the predecessor at index draw minus three. Draw random
once for row quality. Process fields in order, drawing random for
redraw, randrange(4) only on redraw, and random for absence regardless
of value. Compare each uniform to its probability with strict less than.
Reconcile risks and regrets to absolute tolerance 1e-10. Treat a strictly
negative residual within that tolerance as numerical zero.

With M = 2^n, H trajectories, T scenarios and J supplied actions, reserve
128 M² intersection work units, 64 (T+4)(n+1) 3^n for the prior, scenario
and three decision traversals, 128 M (T+1)(n+1)(H+n+1) for block preparation,
pair passes and reductions, 128 n (J+1) for supplied risks and validation
and a fixed 65,536. Reserve 1,024 M plus 64 M(n+1) bytes for the streaming
tables, 512(J+1) for action workspace, 64 n H T for emissions and a fixed
262,144. The wire and compiler remain separately bounded. These charges
are deterministic solver allowances, not measurements of peak RSS.
