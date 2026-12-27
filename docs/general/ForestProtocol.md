# F1 — Can a joint copying channel help when the marginals are exact?

Prospective diagnostic on top of 021902a. The six [L1](LiteralProtocol.md)
public panels have already been inspected. This is model development.
Preserve [all gates](Protocol.md), including the M1 synthetic failures,
all MCMC vetoes, the M2 controls and the requirement for independent
validation. No threshold fitting, production change or registry entry.

## A fully normalized observation experiment

An alternative to the latent attribute model, appropriate only for
hypotheses of record copying. A child can copy a single earlier record.
This allows distortions to persist down a path. No assumption of true
chronology, no causal interpretation, no hard source exclusion. Source
quality is pooled and the two presence masks are ancillary. No scores
from retrieval or Splink enter the model.

Given one order of n rows, a row with i predecessors starts an identity
with weight n or chooses any one predecessor j with unit weight.
Connected components are identities. Summing the parent weights in each
block gives its size. This is the fixed-roster M-EP prior with λ=1 and
discount zero in every order. See [Blei and Frazier, §2](https://www.jmlr.org/papers/volume12/blei11a/blei11a.pdf)
for the link representation. Use the same exact marginal recurrence as
the historical ordered backend with a new generative observation law.
Do not change its API, admissible odds or tests.

For each field project to the first 12 Unicode scalars, including empty
strings, retaining absence separately. No additional normalization.
Define prefixes at depths d=0,3,12 as the first d scalars, including
termination if shorter. Depth zero always matches. Use the normalized
[L1](LiteralProtocol.md) scalar and stop model trained independently
per field and position, extended to 12 positions. Write b(A) for
the resulting mass of a prefix cylinder A, summing over all possible
continuations. Its product stops at termination or d, whichever comes
first. Compute all factors in double precision. Even the smallest
12-factor product exceeds 1e-120 with ≤512 training rows.

For the next present value, use a background urn over **all** earlier
present reports of this field, irrespective of parent or component,

\[
 Q_i(A) = [a b(A) + c_{<i}(A)] / (a + m_{<i}).
\]

Here m counts earlier present reports. The urn captures recurrence
outside the identity. Use a positive plug-in strength a=(1-u)/u,
where u=(1+equal)/(2+total) on training negative pairs with both
values present at depth 12. This heuristic ignores base collisions.
Its parameters are fixed for the experiment. No test frequency is
used for fitting. The urn's predictive updates use preceding values
only. A root draws the two fields independently from their current Q.

For a child first draw two depths from π. In each field draw from
Q conditional on sharing that prefix with its parent. If the parent
is missing, draw without restriction. An absent child field contributes
unit mass and no update. Every active cylinder contains at least its
anchor, hence has positive mass. These conditional draws normalize.
Let h_f(d) be one for a missing endpoint and otherwise the indicator
of prefix agreement divided by Q of the **parent's** cylinder. Then

\[
 w_{ij}= \sum_{d,e} \pi_{de} h_1(d)h_2(e)
\]

is the child density relative to the root density. It is never zero.
A single choice of parent is marginalized, so overlapping pair factors
are never multiplied. One-step normalization at every history proves
normalization for the full marked sequence conditional on masks.

Use only completely present positive training pairs. Count the longest
observed matching depth in each field, add one per cell to the 3×3
table and normalize. This plug-in proxy can confuse chance agreement
with copying and oversample large groups. Record support and refuse
zero complete positives. Compare that joint table to the outer product
of **its own marginals**. Thus only dependence changes. Never refit on
held-out records. No parameter uncertainty or transport claim.

## Exact computation and order sensitivity

Take exactly 100 ordered permutations with replacement from successive
calls to CPython 3.13.18 Random(20261230).sample(range(n), n). Fix the
same list before seeing the features for both channels. The list, with
equal prior weights, defines a finite latent design. It does not recover
an exchangeable posterior over all n! orders.

Conditional on data and order the pointers are independent since the
urn history is observable. Normalize the row by D_i=n+Σ_j w_ij. Repeat
for k<i with same-block diagonal one and different-block diagonal zero,

\[
 P_{ik}=\sum_{j<i} w_{ij}P_{jk}/D_i,\qquad
 C_{ik}=(n+\sum_{j<i} w_{ij}C_{jk})/D_i.
\]

Restore original row coordinates before any comparison. The root
reference B=∏ Q_i(x_i) over present fields is invariant to order by
the rising factorial identity. Use one value in log space and check agreement across orders. Each
order's log evidence is log B + Σ log(D_i/(n+i)). Use log-sum-exp on
relative evidence for order weights and restore log B for absolute
evidence. Mix both tails by those posterior weights. Refuse nonfinite
values, underflow of positive weights or terms, inconsistent tails,
or invalid permutations. Report maximum posterior order weight,
inverse sum of squared weights (a concentration summary only), maximum
and mean pair range over the 100 conditional orders and count above
.10. This range describes sensitivity, never a convergence diagnostic.

## Verification and release

Only a private, fixed Python scientific benchmark with NumPy and SciPy.
At most 512 training and 512 test rows with two projected fields,
100 orders, one order of square scratch at a time, no new Rust or
Python product interface. All test pair queries, including noncandidate
pairs, require the full bounded reference calculation. No use in large
rosters. Fail closed on malformed data or resource excess. Only aggregate
JSON from the fixed pinned sources may exit the worker. No literals,
labels, memberships, orders, query indices, traces, fitted tables,
credentials or exception text. Always ineligible, abstain and no publication.

Before public runs test independent enumeration of all pointer choices
up to n=8, partition mass, absolute evidence, both tails and order
mixing, with missing fields, repeated and unseen values, varied sources,
termination, permutations, and a finite-alphabet normalization check.
Require absolute error <1e-10. Include no-copy prior, joint versus
independent, numerical and malformed-input controls. Run on pinned
Linux BuildBuddy with no test-result reuse.

Use all six unchanged L1 folds and admissible pair sets, including
the original closed-component assumptions. Report both channels, the
same training prevalence and full-field Splink, the L1 fixed-model
2,000 paired entity bootstrap with stream 100 + dataset index, both
losses, ECE, slope, PR and risk-coverage. Report joint minus independent
and joint minus both controls, without selecting. Verify denominators
and controls against frozen L1. Earlier v1 empirical log-loss is finite on
Cora alone. All six v1 panels remain unqualified. These data cannot
certify noninferiority.
Keep costs separate from sampler benchmarks. No production decisions.

## Binding clarifications before implementation

Adopt the [math](MathForest.md) and [boundary](SecurityForest.md)
conditions on 0a418a2. All positions are zero-based. Retain the seeded
multiset, even duplicate orders. Normalize each channel separately.
Use two passes with at most 17,843,302,400 multiply-adds for the
two marginal recurrences across both channels and 100 orders on
512 rows. Preflight the full frame. Also count at most 130,816
distinct pairs and 2,000 resamples in batches of eight. Include
Splink, data preparation and scoring in total costs. Report absolute
log evidence with the uniform order prior. Use the same stream
formula as L1, based on the index in DOMAINS.
