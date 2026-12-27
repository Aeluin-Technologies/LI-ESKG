# LI-ESKG v2 · Probabilistic foundations

Design for review against [the paper](../../papers/paper.pdf) §§4–7, 9 and
Rust revision `99571d2`. These are conditional mathematical results and
requirements for new capabilities. They imply no implementation, empirical
calibration, formal verification or deployment claim. [Identity](LI-ESKG-v2-Identity.md)
defines the sample space and decisions. [Inference](LI-ESKG-v2-Inference.md)
defines admissible computations.

## Scope of a probability

Keep the paper's triple of authoritative host graph K, durable resolution
ledger L and disposable workspace W. Freeze one authorized design D per
semantic batch. It fixes the observation frame, source coverage, event and
record cuts, population, permitted host and ledger views, model artifacts,
gates, selection mechanism and capabilities. Include all provider randomness
affecting the realized design. State the target population before blocking.
The evidence X comprises admitted measurements, quality and missingness
under D. A second retrieval of X contributes no new measurement.

For the finite profile let U = (Z,S,R). Z includes a partition of proposed
births and assignments to represented identities, outside-gate or noise.
S denotes unobserved, time-indexed states and R typed, hypothetical relation
variables with an absent alternative. Use a singleton inactive state for
an unused auxiliary variable so unused labels cannot inflate a world's
mass. Define a finite, nonnegative prior weight b, admissibility predicate
H and finite log factors f indexed by admitted groups g. Each group has
an ordered scope and owns a declared contribution. Define

$$
w(u)=1_{H(u)} b(u\mid D)
\exp\left(\sum_g f_g(u_g;X,D)\right),\quad
B=\sum_u w(u),\quad q(u\mid X,D)=w(u)/B.
$$

Require positive finite B. Empty support is a model conflict. Arithmetic
failure or an incomplete search is a different failure. A marginal sums
over all compatible worlds. If only Z and S travel to another engine,
sum out R or carry it as an explicit auxiliary with its joint dependence.
A sample of R alone conveys no equality or causal direction.

* A normalized conditional energy model defines a distribution over its
  declared domain. Its numerical probabilities require external calibration
  evidence before operational risk decisions.
* A Bayesian interpretation requires a proper population prior, selection,
  measurement and missingness model. After conditioning on feasibility,
  factors must multiply to the likelihood up to a common positive constant
  independent of U. Integrate nuisance parameters jointly or declare a
  fixed training estimate and conditional uncertainty. Bayes' formula
  then gives q by cancellation of the constant.
* A candidate-restricted law equals a full law conditioned on retention
  only when weights on retained worlds are proportional. Re-fitting priors
  inside a gate generally changes this target. If discarded mass is known
  to be δ < 1 and conditioning is the sole change, total variation is δ.
  On the discarded set the absolute difference sums to δ and on the
  retained set renormalization adds δ. Thus any event shifts by at most
  δ and a loss in [0,M] shifts by at most Mδ. Empirical gate recall does
  not certify δ for an individual run.

## Evidence models

For a declared match event M and comparison vector c, the
[Fellegi–Sunter](https://doi.org/10.1080/01621459.1969.10501049)
baseline uses the ratio p(c|M,D)/p(c|¬M,D). Adding field log ratios
requires conditional independence in both strata. A field forced equal
by selection contributes ratio one within that block. Fit both priors and
class frequencies under the same sampling scheme. Record smoothing,
source pair, reliability, exposure and missingness. An ignorable missing
channel integrates to one under its conditional measurement law. For
informative missingness include its indicator likelihood. A denied channel
is outside the authorized design and supplies no missingness signal.

A calibrated binary posterior p under prior π yields a log ratio
logit(p) − logit(π) only with the same event, selection and class laws,
and 0 < p,π < 1. This follows by division of posterior by prior odds.
At p = π = 0.9 the contribution is zero. Reject undefined endpoints or
require a separately qualified finite calibration transform. A binary
complement does not determine separate clutter and birth emissions.
For multiple classes with positive reference priors the corresponding
likelihoods are proportional to posterior divided by prior per class.

Jointly model correlated modalities or factor by a declared chain rule,
e.g. p(image|U) p(text|image,U). OCR deterministic given the image then
adds no odds. For common sensor bias T use a single sum over T of the
product of conditional emissions. Likewise a shared business relation
has potential

$$
\sum_r p(r\mid z,s,D)\prod_j p(e_j\mid r,z,s,D)
$$

when the emissions are conditionally independent. For a fair binary
relation and two positive reports, each with probabilities 0.9 given
presence and 0.1 given absence, this gives 0.41. Eliminating a fresh
relation per report gives 0.25. With no reports the normalized relation
prior sums to one. A workplace shared by two distinct people is a
counterexample to inferring identity from common neighbors.

## Linkage uncertainty at the analysis boundary

LI stays an independent Rust library. The host supplies validated definition
and authority bindings, coordinates studies and retains revision dependencies.
GOL owns contract checking, ESKG accepted representations and Amarth
causal structure, identification and mechanisms. LI exports an immutable
joint law or coherent weighted draws under [Inference](LI-ESKG-v2-Inference.md).
These requirements instantiate the host scientific contract, draft 2.

Let V = (G,θ) denote causal structures and parameters, h(v|u) a proper
conditional prior given X,D, and ℓ(u,v) the likelihood for additional Y
given U,V,X,D. Count each stochastic measurement once. Shared conditioning
covariates are permissible. Overlapping measurements require a reviewed
joint error and selection model. With an auxiliary copy v′ define

$$
m_0(u)=1,\qquad m_\eta(u)=\int h(v'|u)\ell(u,v')^\eta\,dv'
\quad (0<\eta\le1),
$$
$$
\pi_\eta(u,v)=
\frac{q(u)m_\eta(u)}{\sum_w q(w)m_\eta(w)}
\frac{h(v|u)\ell(u,v)}{m_1(u)}.
$$

Require common support and positive finite required normalizers for every
positive-weight U. A zero conditional is a conflict, never an implicit
deletion. Integration over V cancels the last fraction, proving the
following distinctions.

| Contract | Effect on linkage | Admission |
| --- | --- | --- |
| Modular cut, default | η = 0 preserves q for every admitted Y | Forward only. Keep the same draw tape when varying Y. |
| Semi-modular study | 0 < η < 1 tilts by the auxiliary integral | Explicit feedback permit, recorded prior, independently tuned η, sensitivity grid including endpoints and misspecification tests. |
| Joint study | η = 1 cancels m₁ and yields density proportional to q h ℓ | Require q from the same reviewed generative model, shared manifest, separately authorized study revision and bounded coupled evaluation. |

The auxiliary power is inside the integral per
[Carmona and Nicholls](https://proceedings.mlr.press/v108/carmona20a.html).
For two equally likely partitions with equiprobable V and likelihood
rows (1, 1/9) and (4/9, 4/9), first-partition probabilities at
η = 0, 1/2, 1 are 1/2, 1/2, 5/9. Powering m₁ instead would give
√5/(√5 + 2) at the midpoint. The conditional first-state probability
given the first partition stays 9/10 throughout.

For a common identified estimand with conditional means μᵢ, variances
vᵢ and normalized linkage weights aᵢ, use μ = Σ aᵢ μᵢ and
Σ aᵢ [vᵢ + (μᵢ − μ)²]. Expanding the conditional second moments
proves this decomposition. Estimate sampling error separately. Two
equally probable bijections of treated and control records to outcomes
0 and 1 yield contrasts ±1, mean zero and between-linkage variance one.
A favorable plug-in match fabricates certainty. Require the analysis
owner to check treatment versions, units, populations, selection,
identification and transport assumptions on each draw. Report weight
without identification or a compatible estimand, then abstain or supply
justified bounds. For example, if 0.2 mass lacks identification and the
effect is bounded in [−1,1], add [−0.2,0.2] to the unrenormalized
identified contribution. Without such bounds this interval is unavailable.
See [probabilistic linkage for causal studies](https://arxiv.org/abs/2002.09119).

## No self-confirmation

Keep probabilistic cycles within one evaluation distinct from well-founded
provenance across revisions. Trace every input through training, selection,
imputation, embeddings, predictions, summaries and host exports. Reject a
descendant of the target identity conclusion used to confirm that conclusion,
including through a renamed feature, candidate ranking or a new operation ID.
A cut must reject outcome-driven changes even to candidate support. Coupled
studies integrate original measurements once and have no automatic operational
write-back. Record the six dependency kinds separately, including logical
proofs, probabilistic factors, causal study assumptions, associative retrieval,
provenance ancestry and execution order. A downstream estimate is never a
fresh likelihood. A genuinely new blinded measurement can start a successor
run under a new authorized cut. Model adaptive sampling if the previous
decision influenced collection. Refuse missing lineage. No structural
lineage check proves the scientific independence of two captures.

## Cross-review vector for LI/2

Use the common scientific draft 2 fixture in addition to the midpoint
counterexample. For uniform binary U,V and likelihood rows (1, 1/4) and
(1/4, 1/4), the auxiliary row means at η = 1/2 are 3/4 and 1/2.
At η = 1 they are 5/8 and 1/4. Thus the first partition has mass 1/2,
3/5 and 5/7 respectively at η = 0, 1/2 and 1. Its conditional first
V state has probability 4/5 in all three modes. Repeat with a copied
likelihood root under another issuer. Reject duplicate consumption before
any reweighting. The [architecture](LI-ESKG-v2-Architecture.md) separates
study and operational revisions even at η = 1.
