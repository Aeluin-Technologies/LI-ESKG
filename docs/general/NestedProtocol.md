# K2 · Partial preservation and differences between two sources

Prospective follow-up to f341cb8. The [K1 experiment](KeyResults.md)
allowed either an exact shared projection or a complete redraw. Test
whether keeping a common projection when only one field is preserved
changes this tradeoff. Use the same evaluation rosters, queries, full
reports, A dictionary, T labels, prior and exact target integration.
No new provider, candidate restriction, calibration, source constraint,
default, decision or change to the original gates.

## Motivation and a K1 limit

The following descriptive calculation was made after K1 scoring and
independently checked before K2. In K1 with projected key (3,3), write
n for roster size, d for the number of distinct keys and g for the
number of output groups. On all three DBLP–ACM frames d>g, so g−1
keys are repeated. The largest multiplicity is at most b=n−d−g+3.
The other g−2 repeated keys each use at least one extra occurrence.

Given M retained positions, D=n+M, two different keys link with
probability at most b/n. Two retained endpoints cannot share a table.
One retained gives at most b/D. Two fresh endpoints give at most
(1+Mb/D)/(D+1) since the sum of squared retained table sizes is ≤Mb.
The bound survives averaging over rates and allocations. Therefore p
discordant positives among N admissible pairs alone impose Brier and
log-loss floors p(1−b/n)²/N and p log(n/b)/N. The (b,p,N) triples are
(7,129,65095), (6,133,64900) and (9,124,65311). Even these optimistic
floors exceed 3.73 and 1.95 times the respective frame's Splink scores
on all three. No population inference or claim about other laws follows.

## Probability model

The [latent-entity approach](https://arxiv.org/abs/2301.02962) and
[urn representation](https://people.eecs.berkeley.edu/~jordan/sail/readings/archive/blackwell-macqueen.pdf)
motivate this experiment. The following nested channel and calculations
are specific to this study. Keep the same static [joint Q](KeyProtocol.md)
on the first six Unicode scalars per field, including masks, estimated
only on A. For each new entity sample H independently from Q. Denote
the fine projection (3,3) by h and its coarse projection (3,0) or (0,3)
by a. Ignore the mask of the omitted field. Use their exact masses
q_h and q_a. Conditional on H and on the source s of an observation,

* with probability f_s, report from Q given the same h as H,
* otherwise with probability c, report from Q given the same a as H,
* otherwise draw independently from Q.

The three probabilities are f_s, (1−f_s)c and (1−f_s)(1−c). Each
branch is normalized and the marginal report law remains Q. A redraw
can still agree. In the middle branch the unretained field follows
the background conditional on the retained prefix. This is a joint
observation likelihood with dependent faults. Masks are part of the
observation. Source effects concern preservation, without a claim to
identify individual errors, general MNAR, temporal change or causality.

Keep standard M-EP(1,0) with θ=n on all U. For each coarse choice
compare the following laws. Source labels 0 and 1 are part of the
authorized frame. Do not assign new source labels from the data.

| Arm | f | c |
| --- | --- | --- |
| Joint control | 1/2 shared | 0 |
| Equal total | 1/4 shared | 1/3 |
| Partial | 1/2 shared | 1/2 |
| Pooled | 1/4 or 3/4 with equal prior | 1/2 |
| Hierarchical | two rates in {1/4,3/4} | 1/2 |

Equal total preserves the original 1/2 probability of retaining any
key. Partial preserves the original 1/2 probability of retaining both
fields. For the hierarchical arm draw a common high or low state with
equal probability. Independently given this state each source takes its
rate with probability 3/4 and the opposite with probability 1/4. The
four ordered cells have probabilities (5,3,3,5)/16. The marginals are
the same as for the pooled experiment. A single observed source in the union of T and U must
give the same predictions under these last two laws.

At each rate cell sum over latent H once per labelled T block,
conditional on that partition. For report x use the mass ratio

    R(x,H) = (1−f_s)(1−c) + (1−f_s)c I[a(x)=a(H)]/q_a(x)
             + f_s I[h(x)=h(H)]/q_h(x).

Use a positive expansion or exact integration over a complete support
including residual mass. Training and prediction rosters share only
the rate cell conditional on Q. Update cell weights with all T block
evidences, then with the U marginal likelihood. Integrate both tails
jointly. Include the product of complete Q factors for absolute log
evidence. Report first and second rate moments before and after U.
Do not mix the two coarse projections or the prior designs.

## Elimination at fixed rates

Divide out Q. Assign report rows to fine, coarse and fresh categories.
Seat the fine rows first, then the coarse, then the fresh rows. This
is a summation order. The original θ never shrinks.

For each fine key h of multiplicity k, let m be its fine count. Its
polynomial coefficient is the Poisson-binomial mass for m under the
source f values times (α_h rising m)/α_h^m with α_h=n q_h. Given m,
tables follow the restaurant at α_h. Select fine positions within
source uniformly given the source counts. Distinct fine keys have
disjoint tables. Single-occurrence fine keys within one coarse group
can be pooled by source. Every retained member of such a pool occupies
a distinct table. Multiply the fine polynomials within each coarse key.

For m fine rows within a coarse group of size k, append l rows chosen
uniformly among the u=k−m remaining rows. Multiply by Binomial(u,c)
mass at l and (α_a+m rising l)/α_a^l, α_a=n q_a. These factors follow
by adding each new observation to occupied tables or starting a new
one with this coarse key. Sum by m+l. Multiply coarse polynomials.
With M total nonfresh rows the terminal factor is θ^M/(θ rising M).
Coarse singleton keys can be pooled by source with binomial retention
probability f_s+(1−f_s)c and all retained tables distinct.

### Marked moments

Given assigned table sizes b_j and m seated rows, keep the ordered
pair counts J=Σ b_j(b_j−1) and L=m(m−1)−J separately. Never recover a
tiny disagreement from a near-one probability. For α the concentration
at the next level and D=α+m, two arriving rows have link and split
probabilities

    P = (D+m+J)/(D(D+1))
    S = (α(α+2m)+L)/(D(D+1)).

At m=0 use P=1/(1+α), S=α/(1+α) to avoid squaring tiny α.
One old row with table size b and an arriving row link with b/D
and separate with (α+(m−b))/D. Conditional on the old partition,
exchangeability of the arrivals permits any endpoint to arrive first.
The expected updated J is

    J' = J + 2l(m+J)/D + l(l−1)P.

Carry the following joint, probability-weighted marks by count.

* For one tag, when waiting, carry mass and J. When seated carry mass,
  b and the number m−b outside its table.
* For two distinct tags, carry linked and split mass when seated,
  mass and J,L when both waiting, mass and b,m−b when just one seated.
* When joining independent fine groups add J values. Add L values
  and twice the product of counts. Tables on opposite sides differ.
  Increase outside counts by the opposite occupancy. For tags on
  opposite sides multiply their single moments, including J and L
  weighted by waiting status. Keep single waiting L as needed.
* At the coarse step, zero, one or two of the waiting tags join by
  hypergeometric selection. Apply P,S and the mixed law above.
  Old seated sizes have conditional expectation b(1+l/D).
  A newly seated tag has expected size 1+(m+J)/D+(l−1)P. Its expected outside occupancy
  is (αm+L)/D+(l−1)S. For surviving waiting
  tags use their joint moment with J' above. The seating subset does
  not depend on old table sizes given m,l.
* At the root all waiting tags join. For different coarse keys the
  two pre-seated tags are incompatible. Use the K1 forward and
  backward count recurrence with excess J. Earlier waiting tags carry
  both their mass and its product with accumulated J. Their seated
  counterparts carry weighted size. Within a coarse key use its pair
  marks. At the root one or two fresh endpoints have link probability
  at most 1/2, allowing safe complements for these terms only.

## Operational and scientific gates

Only a private bounded Rust solver and a closed Python research wire.
Use T and U sizes 2–512, source values 0 or 1, dense training labels,
common canonical fine and coarse indices (T then U), consistent parent
mapping, finite positive masses ≥1e−200 on represented keys and valid
hierarchical simplex constraints. The host owns the dictionary, roster
authorization, verified T membership, independence and provenance.
No U labels, individual predictions, strings, arbitrary energies or
authority claims in the solver request. Return grouped confidential
tails and aggregate diagnostics only. Require work and storage bounds,
periodic cancellation, 16 MiB request, 32 MiB reply, finite values,
positive required tails and no partial estimates on refusal.
Log-normalize count transitions. Record lost weights and products.
These counters cannot certify a uniform numerical error bound.

Independently sum normalized finite latent laws and canonical
partitions through eight rows, including missingness, different
sources, nested collisions, rare keys, coincident supports, permutation
and singleton pooling. Check normalization, evidence, both tails and
rate updates at absolute error <1e−10. Compare rare log tails too.
Require K1 equivalence for c=0 under both projections and exact
single-source equivalence up to that tolerance. Stop before panel
scoring on failed gates. Test malformed inputs, cancellation and
quota refusals.

Use all twelve [K1 frames](KeyResults.md) as inspected diagnostics,
never as a selection or calibration sample. Reproduce the K1 fixed33
control and F4 prevalence and Splink scores and intervals to 1e−10.
Use the same 2,000 paired fixed-fit entity bootstrap draws per frame
and report both losses, calibration, AP and risk-coverage. Compare all
eight new fits with fixed33 and Splink (including 2% and 5% margins),
each hierarchical with its pooled fit, pooled with partial and each
first-field fit with its second-field counterpart. Report all frames
including failures. Do not treat repeated frames as independent domains.
Unknown effects, source transfer, joint four-domain noninferiority,
convergence of other targets and production support remain unproven.
Every result abstains.

## Admission for one rate cell

Keep one estimate per Rust call. Only accept the seven fixed triples
(f₀,f₁,c) above, by name. Root layers store just the count transitions
and suffix moments, at most 2n(n+1) weights and n(n+1) summaries.
Release every child convolution before building its successor. At the
root retain only compressed coarse summaries, one earlier tag vector
and a bounded upper-triangle output. Checked classes and maps fit in
the fixed overhead. Python integrates the two finite priors
from the four shared component predictions including log evidences.
For each repeated coarse key j, k_j is the number of rows and v_j the
number of tag classes. Within a repeated fine key one class per present
source suffices. Pool single fine keys by source within their parent.
Let C = Σ (k_j+1)²(v_j+1)² and B = Σ (k_j+1)(v_j+1)², over repeated
coarse keys only. Reserve before marked elimination

    work = 128(t+n+1)² + 128(n+1)³ + 512 C
    bytes = 2^21 + 384(n+1)² + 512 B + 128(t+n+1).

Admit up to 60 billion accounting units and 256 MiB per Rust call.
Use checked or bounded arithmetic. The quadratic term covers training
and validation. Sequential convolution across fine keys entails at
most 3(k+1)² transitions within a coarse group with O((v+1)²) marks
each. A further (k+1)² transitions append the coarse rows. Compress
the root suffix coefficients by local count before summing within
group pairs. The root count transitions across all coarse groups are
bounded by 2n(n+1), with at most n earlier tag passes. Reserve solver
memory separately from wire, language runtimes and host scoring.
Use at most 14 K2 solver calls per frame and process one projection at
a time. Keep no row-by-row matrix in the production engine.

## Conditions before implementation

Adopt the [mathematical corrections](MathNested.md) and [boundary
requirements](SecurityNested.md) in full. Keep directly weighted
outside counts at each fine merge. Sums of q_h/q_a per parent and
the sum of q_a must not exceed 1+1e−12. Never renormalize input.
Compute T by a positive expansion about the all-fresh term. Add
parent-only excess over that term and then the extra term for
each precise latent key within its parent. Preserve small differences
with log1p and expm1. One-source equivalence concerns the observed
source and predictions, without identifying the other source's rate.

Use names joint, equal, partial, low_low, low_high, high_low and
high_high. Construct parents by index order, repeated children first
in fine index order then the sibling singleton pool. Append the
overall singleton pool last. Within each child or pool group rows
by present source in increasing order. Return the upper triangle
in lexicographic order, omitting a self-cell only for size one.
Encode both projections separately with a common fine dictionary.

Use two aligned seven-arm bootstrap calls, one per parent choice,
with prevalence, Splink and fixed33 repeated. Record 56 contrasts
for each loss. For each of eight arms subtract each of fixed33 and
Splink multiplied by 1, 1.02 and 1.05. Within each projection
subtract pooled from hierarchical and partial from pooled. Finally
subtract second-field from first-field for each corresponding arm.
No multiplicity correction or simultaneous inference. Count failures
explicitly, withhold study completion on any missing comparison.
Test the corrected one-arrival size and very small parent directly
in addition to the exhaustive comparisons.
