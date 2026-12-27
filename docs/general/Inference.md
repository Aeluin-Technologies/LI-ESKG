# Generative v2 inference, diagnostics and decisions

Design for review, based on c7973d78f308076ac8501c459403cee5672c804f.
The current v1 Rust sampler checks a two-source four-row example.
Its scalar and pair diagnostics screen a data-dependent subset of pairs
at MCSE 0.025. On the noisy pairs and triples all five long runs failed
the screen. On Restaurant four passed yet their symmetric Binder
proposals each included 43 false links. These are separate problems
of posterior computation, evidence fit and action selection. Preserve
v1 as a pinned comparison. Apply the stricter v2 diagnostic contract to
new MCMC qualification, including any v1 run considered for promotion.

## One target per experiment

Freeze the authorized roster of n rows, temporal trajectories, sources,
missingness mechanism, training cut, parameter scenarios, interaction
graph, model versions and prior. Keep audit digests of these inputs apart
from execution choices. A query list changes what we measure. A candidate
list can change where we propose moves. Neither changes the target.

Let θ be a **single global** index with weights wθ on parameter and shared
quality scenarios. For each block B draw a trajectory h with probability
πθh. Multiple distinct entities can have identical attributes. Conditional
on θ and h, the emission log mass ℓθih includes the joint presence pattern
and the observed fields of row i once. Row-only quality can be integrated
inside each emission. Document or source quality shared across rows must
be conditioned on jointly and then integrated **outside** their product.
This contract requires conditional independence of row emissions after
the stated conditioning. Do not send cross-entity factors through this
interface unless a valid conditioning argument is available.

    SθBh = Σ(i in B) ℓθih
    Fθ(B) = Σ_h πθh exp(SθBh)
    Fθ(∅) = 1
    L(P) = Σ_θ wθ ∏(B in P) Fθ(B)
    p(P | X,R,S,T) = prior(P) L(P) / Σ_Q prior(Q) L(Q)

The finite mixture prior on θ is fixed before scoring evaluation labels.
The observations update θ as well as the partition. Multiplying
per-block sums over θ would give each block its own parameter scenario.
Mixing separately normalized posteriors using wθ would likewise implement
a different model. If scenarios approximate a continuous distribution,
report their construction, number and sensitivity. Exactness then refers
only to that finite approximation. For MNAR perturbations with no defensible
probability weights, run the full target separately at each setting and
report a sensitivity envelope. Refuse an apparently identified pooled fit.

Store S as additive sufficient statistics. For a fixed roster, removing
one row and adding it elsewhere only changes two blocks. Recompute the
affected scenario masses and global normalization. A roster change can
alter even untouched block probabilities and the prior on block counts.
Do not recycle a posterior across new evidence, parameters, versions,
rights or sizes without a valid update proof.

## Priors and exact oracle

Use the registry selection and its validity checks. After removing row i,
let k be the number of occupied blocks, s the destination size, d the
discount, p the geometric success parameter, and n the original fixed size.
The factors below are proportional to the prior mass of each reallocation
conditional on the remaining partition. The same constant cancels for every
destination including birth.

| Exchangeable prior | Birth b(k) | Join j(s) |
| --- | ---: | ---: |
| DP or Pitman–Yor | θ₀ + kd | s − d |
| M-EP | λn + kd | s − d |
| Geometric ESC | (k+1)p | (s+1)(1−p) |
| Poisson–geometric Kolchin | ρnp | (s+1)(1−p) |

These reproduce the fixed-n registry ratios. θ₀ denotes concentration,
distinct from the global scenario θ. Count growth and singleton frequency,
size tails, largest block share and occupancy on disjoint populations
inform the choice. Large persistent entities or long repeated series
cannot be routed to a microclustering family by default. Keep the ordered
and legacy block laws on their explicit compatibility paths. Multiplying
the ordered law by a second set of observation factors can double count
evidence. The default profile selects no statistical family.

For n up to eight, enumerate restricted-growth strings in roster order.
There are 4,140 partitions at n=8. Use a normalized categorical law over
the complete list. In log space subtract the log sum of the prior weights
before computing absolute log evidence when the registry exposes only
proportional weights. The exact conditional distribution is obtained by
normalizing the prior times L. Return both tails of every requested
co-reference probability by independently summing agreeing and disagreeing
worlds. Retain all canonical worlds and their masses. Marginal MAP means
maximizing the **partition** probability after summing h and θ.

Check independently by constructing labelled set partitions with a
different recurrence or by a subset recursion. In the subset recurrence
choose the least remaining row and enumerate its possible blocks B.
Track remaining block count, multiply block factors Fθ(B) by
∏(r=1..|B|−1) j(r), and at the top multiply by ∏(u=0..k−1) b(u).
Compute normalized evidence and every pair marginal, with a second sum
restricted to together worlds. Further independently sum over explicit
latent assignments on tiny cases. Require absolute errors below 1e−10
for the probability sum, each marginal, and each exhaustively enumerated
discrete observation law. Exercise dependent attributes, two or more
sources, repeated documents, missingness and at least two scenarios.
Check the normalization of a missing observation by summing the mass
of the absent case plus every admissible present value, never by
treating missing as a wildcard of weight one when the mask is informative.
That last gate belongs to the typed emission compiler. Generic finite log
tables alone cannot demonstrate it. Exhaustive guarantees do not apply
to the empirical Monte Carlo estimates.

## Five invariant transitions

The [2024 review by Aleshin-Guendel and Steorts](https://doi.org/10.1146/annurev-statistics-040522-114848)
reports a simulation where a common single-site Gibbs sampler fares
poorly against alternatives. This motivates a matched comparison rather
than an unconditional kernel ranking. Use the same θ scenarios, trajectories,
likelihoods, prior, queries, roster, seed schedule and compute limits.
Record actual time per retained effective sample. Change only one
target component or the sampler at a time.

For auxiliary and partially collapsed variants use a fixed map g(h).
Define Fθ(B,c) by summing only h with g(h)=c, without renormalizing π
within c. Each occupied block has one retained c. These cases are
marginals of the same joint model.

| Method | Retained variable | Transition |
| --- | --- | --- |
| Auxiliary Gibbs | h | g is identity |
| Partially collapsed Gibbs | latent class | g is a declared, nontrivial coarsening |
| Fully collapsed Gibbs | none | g is constant |
| Uniform split–merge | none | collapsed sweep plus uniform anchor move |
| Guided split–merge | none | collapsed sweep plus a fixed mixture of candidate and global anchors |

At each sweep draw θ from weights wθ ∏_B Fθ(B) given the partition,
then each c from Fθ(B,c)/Fθ(B). This **joint refresh** discards every
old c before any subsequent update uses it. Equivalently a conditional
Gibbs update of θ given the retained c must use Fθ(B,c) everywhere.
Do not mix the two refresh schedules. With θ and the remaining classes
fixed, remove i and discard a vanished singleton's class. Draw the new
assignment with weights

    existing B : j(|B|) Fθ(B ∪ {i},c_B) / Fθ(B,c_B)
    birth      : b(k) Fθ({i})

For a birth, immediately sample its class using Fθ({i},c)/Fθ({i}).
This is a blocked conditional of assignment and the new singleton's
auxiliary variable. For a surviving destination its class is unchanged.
Every retained auxiliary has its exact full conditional at refresh.
An unconstrained all-positive channel gives positive probability to
every destination. If partial collapse cannot form an intermediate
coarsening, reject the requested variant. Never silently rename the
collapsed or auxiliary result. See the graphical motivation in
[Marchant, Rubinstein and Steorts](https://arxiv.org/abs/2301.02962)
and the conditioning strategy in [d-blink](https://arxiv.org/abs/1909.06039).
Neither reference is an identity claim for this traversal.

For split–merge, after a collapsed sweep, sample two anchors independently
of current labels. Select an unordered pair uniformly from the entire
roster, or with a fixed probability 0.8 from the frozen unique guide list
and otherwise uniformly. Fall back to uniform when there are no guides.
The same pair proposal occurs in each direction and every pair has
positive probability. If separate, merge deterministically. If together,
keep the two anchors apart and allocate the other m−2 members independently
by fair coins. For the selected anchors, the split proposal probability
is 2^(2−m). The log Hastings adjustment is +(m−2) log 2 for a split and
its negative for a merge. Use the change of log prior plus log likelihood
conditional on the current θ. Marginal partition scores for reporting
must instead integrate θ. Alternatively a fully θ-integrated move requires
a new draw of θ before any further conditional use. Count forward and
reverse attempts and acceptances including burn-in. Larger acceptance
alone confers no precision claim.

Retain equal mass per complete post-warmup world including repetitions.
Monitor pair indicators from those worlds. Conditional pair estimates
can separately accumulate the probability of choosing the other
endpoint's current block, for each orientation when updated. Preserve
the complementary tail, especially near one. Never interpret a list
of log targets as empirical frequencies. Record numerical rejection
when probabilities, rates or normalization cannot be represented.
All finite random-number generators have resolution limits.

### Global scale

The standard kernel scans occupied destinations and accepts only bounded
finite projections and explicit queries. Never allocate a dense similarity
matrix. Require a preflight including compiled emissions, sufficient
statistics, query estimates, guides, retained draws and temporary scratch.
Abort on cancellation, invalid dimensions, exponent range, inconsistent
budgets or changed authority. A partial computation grants no release.

A scalable collapsed variant can decompose the conditional into positive
terms. For a fixed global θ and occupied destination B, let

    a_Bh = j(|B|) πθh exp(SθBh) / Fθ(B).
    mass(B) = Σ_h a_Bh exp(ℓθih).

Maintain the block weights a_Bh in one sum tree per trajectory h. Sample
birth or an auxiliary h weighted by exp(ℓθih) times its tree total, then
a destination from that tree. Discard h. The marginal destination weights
are unchanged. Update the removed and inserted slots only. Rebuild
the trees after a changed θ, or keep one collection per θ under a
separate memory admission bound. A sweep costs approximately
O(n H log n + H q) for H profiles and q requested pairs, plus parameter
refresh and output. A query must use the sum over h, not only the drawn
h. Compare both conditional tails to a direct scan on small and
adversarial cases. The earlier size-only grouping for pair energies
does not generally hold for attribute states. The 4,096-row gate must
include all four chains, 512 warmup and 1,024 saved sweeps per chain,
up to 16 fields and 16 sources, 200,000 candidate edges, preparation and
index costs. On a pinned BuildBuddy Linux runner with 8 vCPU and 32 GiB,
require elapsed time ≤30 minutes and peak memory ≤16 GiB with test result
caching disabled. Record CPU, elapsed time, memory, I/O and worker identity.
An unevidenced worker class or convergence status is not a pass.

## Diagnostics and decisions

Use [rank and folded split R-hat](https://arxiv.org/abs/1903.08008),
[ArviZ ESS](https://python.arviz.org/en/v0.22.0/api/generated/arviz.ess.html)
and [ArviZ mean MCSE](https://python.arviz.org/en/v0.22.0/api/generated/arviz.mcse.html)
in the scientific worker. Four or more dispersed chains are required.
Before seeing outcomes pin the monitored pair list and which entries
are critical. Include difficult alternatives, different source types
and candidates near the action boundary without consulting evaluation
truth. An additional retrospective worst-case screen may only veto a
result. It cannot replace this list. Trace label-invariant block count,
largest size, log marginal target, selected membership indicators and
relevant parameter scenario occupancy. Require both the conditional
and empirical between-chain pair ranges ≤0.10 on monitored pairs.
Apply the following conjunctive gates.

| Quantity | Pass condition |
| --- | --- |
| Rank-normalized folded split R-hat | <1.01 |
| Bulk and tail ESS | Each ≥400 |
| Mean MCSE on critical pair indicators | ≤0.01 |
| Mean MCSE on exploratory pair indicators | ≤0.025 |
| Required trace undefined, nonfinite or constant in any chain | Never passes |

A single failed gate returns **indeterminate**. Binary quantile diagnostics
can be degenerate even when the mean is estimable. Report degenerate
components honestly and never substitute raw draw count for an undefined
effective size. At p=.5 a 0.01 mean MCSE requires roughly 2,500 effective
independent draws, appreciably more than the ESS floor. Missing
monitoring, sparse visitation, diagnostic failure and budget exhaustion
cannot certify release. Infinite precision is not implied by a finite
set of passed diagnostics. Report calibration and held-out losses even for
failed models as exploratory quantities only.

Compute decisions from the joint law. A pair joined with marginal p
costs c_merge(1−p). A separated pair costs c_split p. The objective must
respect transitivity. For symmetric Binder use both costs one. For
asymmetric Binder use configurable finite positive costs. Weighted
[correlation clustering](https://www.sciencedirect.com/science/article/pii/S0304397506003227)
with these weights minimizes the same expected loss up to a constant.
Do not count matching actions as independent evidence of correctness.
Use [VI](https://arxiv.org/abs/1505.03339) risk
E[2H(A,P)−H(A)−H(P)]/log n from whole draws with multiplicities.
Exact MAP maximizes full posterior mass. Sampled MAP is a search among
visited worlds by marginal log score, with empirical zero-one risk.
For the exhaustive oracle score every partition. At larger sizes,
search unique actions from at most 64 evenly spaced retained worlds
plus the all-singleton and one-block extremes for Binder, correlation
and VI. Evaluate them over all draws and label every optimum and tie
as restricted to that search. Compute pair losses
from contingency tables or sparse statistics, avoiding quadratic storage.
[SALSO](https://arxiv.org/abs/2105.04451) remains an external search
reference, not proof of optimality. Report normalized expected risk,
ties, diagnostic status, unique candidate before deferral and explicit
abstention. Never select the first tied optimum.

For risk–coverage, vary declared abstention costs and measure
accepted coverage and false-merge risk separately at the pair and whole
action levels. Count missed known links from candidate selection apart
from failures after inference. Bootstrap complete entities with fixed
predictions. For independent audited decision units with zero false
merges, the one-sided 95% upper binomial confidence limit is
1−0.05^(1/N). At least 598 independent units are required to reach
0.005. Pairs sharing an identity do not supply independent units.
Use an appropriate design-based bound for dependent or sampled labels
or mark it unproven. Publication is disabled for all methods, even a
unique recommendation on an exact posterior.

## Additional comparators

| Method | Target-preserving adaptation | Evidence needed before an operational claim |
| --- | --- | --- |
| [Parallel tempering](https://arxiv.org/abs/1501.05823) | On fixed n target prior(P)L(P)^β. Swap replicas using (β_i−β_j)(log L_j−log L_i). Freeze adaptation before retention. | Independent cold chains, swap matrix, round trips, time per effective critical draw. Do not pool temperatures. |
| [Sequential Monte Carlo](https://doi.org/10.1111/j.1467-9868.2006.00553.x) | Bridge on fixed n with incremental weights L(P)^(β_new−β_old), resample then rejuvenate with a kernel invariant at β_new. | Particle ESS, number of surviving ancestors, repeated independent runs and small exact reference. Appending rows requires explicit M-EP prior corrections. |
| [Restricted split–merge](https://doi.org/10.1198/1061860043001) | Replace independent allocations by an ordered restricted conditional allocation. Accumulate every forward and reverse proposal term, including auxiliary launch choices. | Verify detailed balance on small states, mode exploration and critical MCSE at equal elapsed budgets. |
| [M-EP VI and SVI](https://arxiv.org/abs/2507.18101) | Preserve the original prior on sticks. Restrict variational assignment support and optimize with the same typed log emissions and one shared scenario variable. | Check exact log evidence, variational gap, error of critical marginals, sensitivity to truncation, starts, minibatches and memory. No MCMC convergence claim. |

The old VI/SVI worker is a comparator for the old channel only. Its
v1 six-row marginal error near .30 despite a finite lower bound rejects
ELBO-only acceptance. A generic PYP algorithm without θ₀=λn is not an
M-EP reference. For heterogeneous populations compare one likelihood,
prior or inference change at a time, keeping masks and training cuts fixed.
Select on a prespecified development procedure covering calibration,
pair and partition metrics, robustness, uncertainty and resource budgets.
Model preference cannot be inferred from cross-target log scores alone.

## Proposed integration boundary

* Rust owns the typed law, roster validation, prior dispatch, exact and
  Monte Carlo execution and decision invariants. Use
  `li_inference::population::general::infer(law, &request, live)` with
  `Request {selection, budget, method, queries, guides}`. The indexed
  method delegates to `general/large.rs`. Queries and guide pairs must be
  unique sorted upper-triangle pairs. They need not be the same.
* The PyO3 research bridge `licorne.general_infer` accepts a typed projection
  or a bounded precompiled projection for numerical checks. Keep origins
  distinguishable. A raw log table is not proof of normalization or an
  authenticated source. Neither route supplies a journal approval.
* Return canonical worlds, marginal log scores, masses, both requested
  probability tails, maximum conditional gap, scenario draws where
  applicable, work and memory admission and transition counters.
  `benchmarks/identity/general/posterior.py` applies the ArviZ screen and
  scientific comparison on these results. Gate statuses are advisory only.
  No binding can materialize identities or bypass independent verification.
