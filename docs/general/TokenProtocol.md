# F2 — A normalized text channel for ordered copying

Prospective experiment after feeab77. [F1](ForestResults.md) discards
noninitial agreements. Test whether token overlap helps on exactly the
same six previously inspected panels and whether a joint channel helps
after controlling for marginal comparison frequencies. These are development
results. Retain the original [protocol](Protocol.md), every earlier loss,
all diagnostic vetoes, and abstention. No tuning on evaluation labels.

[Marchant, Rubinstein and Steorts](https://arxiv.org/abs/2301.02962)
motivate explicit distortion laws. [Dependence between field comparisons](https://pmc.ncbi.nlm.nih.gov/articles/PMC3766252/)
motivates the joint control. Neither paper is the source of the following
law. It describes copying from one earlier report under a latent order.
It is an alternative generative observation experiment alongside F1.
It does not replace the evolving latent attribute model.

## Projection and background

Keep the two original L1 text fields, source information and presence
masks. Pool sources. Condition on masks, which this experiment assumes
ancillary. Split on literal ASCII space, discard empty tokens, retain
the first five tokens in sequence and the first eight Unicode scalars
of each. No other change, stemming or hashing. A present empty sequence
is distinct from absence. Equality applies only to this projection.
Measure both kinds of truncation. No claim about likelihoods of the
unprojected strings.

Fit a proper root law B independently per field from its N present
training sequences, with T tokens. Require N positive. Let A=1,112,063
be the size of the nonspace Unicode scalar alphabet after excluding only
U+0020. For a nonempty token v of length l at most eight, set

\[
 U(v)=1/(8 A^l),\qquad p(v)=(c_v+U(v))/(T+1).
\]

A new sequence has a length m from zero to five with probability
(N_m+1)/(N+6), then m iid tokens from p. Define B as an equal mixture
of this product law and the empirical distribution of training sequences.
Compute each present field's absolute B mass separately. Combine fields
in log space. No evaluation vocabulary or evaluation frequency enters B.

## Learning the distortion

For a present parent h and a present child x record category 3 on
sequence equality. Otherwise count t positions of x whose token occurs
anywhere in h. Count repeated positions. Give category 2 when t>0 and
3t ≥ 2 max(|h|,|x|), category 1 for remaining t>0 and 0 otherwise.
This statistic is directional. Every training pair with all four fields
present contributes half to each orientation. Use all training pairs
in the declared universe, a closed training partition and separate
4 by 4 counts for linked and unlinked pairs. Reject if either class
is absent. Add one to each cell and normalize the two tables to M and D.
They are finite positive proxy distributions. This training summary
does not establish independence of noisy comparisons or estimate
physical error probabilities. Large entities contribute more pairs.

Compare three prespecified tilts V without selecting a winner.

* Equality uses the two margins of M and D collapsed into projected
  equality versus difference. Take the product of their ratios.
* Overlap uses the product of the full four-category marginal ratios.
* Joint uses the ratio of half M plus half its product of marginals
  to half D plus half its product of marginals. This fixed shrinkage
  preserves each margin and avoids unregularized interactions.

If only one field is observed at both endpoints, use its marginal
ratio alone, collapsed only in the equality arm. If no field is
comparable, use one. The ratios are positive tilt coefficients.
They cannot be used directly as observation likelihood ratios.

## Normalization at every possible parent

For each present child field draw X from its B. Compute the probability
of every comparison category relative to the parent h. Use direct
counts for the empirical component. Under the product component and
given length m, t is binomial with m trials and success probability
q equal to the sum of p over *distinct* tokens in h. Compute its
complement by counting training tokens outside h and adding the residual
U probability. In the cell m=|h|, t=m, give exact equality probability
equal to the product of the individual token probabilities. Give the
remaining event its direct probability by summing disjoint first
mismatches. At position i multiply the exact prefix probability by
the sum of p over other tokens of h and q to the number of remaining
positions. For an empty child and parent only equality is possible.
Keep structural zeroes. Aggregate categories with length weights.

Writing b_f for this probability vector on each comparable field,
compute Z(h,mask) as the expectation of V under their product. A
noncomparable field integrates out. The single-parent likelihood is

\[
 P(x\mid h,R)=\prod_{f:R_f=1}B_f(x_f)\,
 V(c(h,x))/Z(h,R).
\]

The normalizer depends on the parent and child mask. Compute expectations
one field at a time to avoid multiplying two tiny category masses.
Averaging V/Z under the root law gives exactly one for every parent
and mask. The root law and the single-parent law together normalize
the whole sequential process. Do not multiply pair evidence for
overlapping records. The inactive fields, length law and sequence
atoms all enter normalization, including previously unseen strings.

## Inference and controls

Reuse [the F1 recurrence](ForestProtocol.md) on the same M-EP(1,0)
prior, 100 equiprobable order hypotheses in the same multiset, and all
queries. Only the observation law changes. Given an order, each record
selects a root with prior weight n or one earlier parent with unit weight.
Its posterior parent weights are V/Z. No candidate exclusion. Compute
both posterior tails directly, absolute observation log evidence and
order weights from relative log evidence. Fail on lost positive tails,
inconsistent constants or invalid numerical results. Report order
concentration and restored pair ranges for each arm.

Implement the typed channel in Rust with a private closed research
binding. Accept projected sequence pairs, training group labels,
all-pairs or cross-file training design with binary sources, unlabelled
test reports, prespecified arm and budgets. No user weights, guides,
edges, raw IDs, external models, receipts or materialization. Canonical
group labels start at zero and allow only the next unused integer.
Limit training and test to 2–512 rows each, two fields, no empty tokens,
five tokens of at most eight scalars each. Return root log mass, the
positive normalized density ratios in child-major order for all distinct
directed pairs, aggregate training counts and deterministic charges.
Require a private origin, abstention and publication denial. At most
16 MiB per closed request and 8 MiB per output on both passes.
Check cancellation through validation, fitting, counting, normalization,
pair evaluation and return. Hosts authorize and protect all data.
No production path, persistence, Splink change or new default.
Use only bounded research scratch. No large-roster claim.

Before panel execution compare the Rust channel with exact integer or
rational probabilities on adversarial small cases. Include unseen and
near-minimum masses, repeats, empty fields, missing endpoints, length
differences, asymmetric categories, heterogeneous sources and controls
for incorrectly omitted normalizers. Verify the unit total over the
entire child alphabet by an independent sum over comparison categories.
Independently enumerate every parent vector and canonical partition for
two through eight rows under multiple orders. Compare log evidence,
both pair tails and partition probabilities to strict absolute tolerance
below 1e-10. Include malformed wire, resource, cancellation and symmetry
tests. Run the F1 controls unchanged. Only proceed on pinned Linux
BuildBuddy without test-result reuse.

For each panel retain the F1 training split, evaluation entities,
full-field Splink and prevalence controls, component assumptions, all
queries, entity bootstrap stream and 2,000 paired draws. Require the
controls to reproduce. Report Brier, log-loss, ECE, slope, average
precision, calibration bins, risk–coverage, both loss intervals,
paired differences for overlap minus equality, joint minus overlap
and all three arms minus Splink. Report the two margins against
Splink separately. No joint inference across panels, repeated test
selection, ordering guarantee, MCMC regrading or inference of
noninferiority from these exploratory results. Retain all six panels
including failures. No labels, strings, model tables, query identifiers,
individual scores or raw exception messages in public aggregates.

## Binding clarifications before implementation

Adopt the [probability](MathToken.md) and [boundary](SecurityToken.md)
conditions. The joint tilt preserves the smoothed training margins,
not necessarily the predictive margins after weighting B and dividing
by Z. Attribute overlap effects only to overlap minus equality within
F2. Report joint minus overlap as a change of normalized law. F1 uses
a different background. Do not rank methods or infer transport.

The host projects and authorizes disjoint populations. The Rust input
contains two nullable token sequences per row and a separate training
design, All or Cross with both source labels 0 and 1. Reject U+0020
inside any token, empty tokens and non-scalars. Repeated tokens are
intentional. Canonical labels refer only to training. Return
private_token_v1, publishable false, abstain true, absolute root log
mass, ratios for child i and parent j at offset i(n−1)+j−1[j>i],
numbers of complete linked and unlinked pairs, work and bytes. Use
general_token_v1. Never print the binding output or raw request.

For t training and n test rows reserve 16,384(t+n)² + 65,536(t+n)
+ 65,536 work units and 16,384(t+n)+16n(n−1)+1,048,576 bytes per
call. Maximum 17,247,043,584 units and 22,011,904 bytes. Include
validation, token comparisons, ordered training pairs, field counts
and mass, one normalizer per parent and availability subset, and at
most 261,632 directed scores. Apply the absolute solver limits of
10¹² units and 512 MiB. The bounded decoder and encoder are separate.
Python is a fixed private benchmark only. Reserve one arm at a time,
two square marginal buffers and one order at a time, 26,764,953,600
recurrence terms at most for three arms. At most 130,816 queries,
five sets of predictions and 2,000 resamples in batches of eight.

A token probability exceeds 2×10⁻⁵³ for at most 2,560 training tokens.
Even the product term with five such draws, a length weight and half
mixture exceeds 10⁻²⁶⁹. Aggregate one field at a time with positive
sums and structurally distinct impossible cases. Require positive
normal results on representable events. Never exponentiate absolute
log evidence. Test nonzero tiny probabilities on a log or relative
scale as well as absolute error. Reconcile all canonical partition
masses using summed within-block parents against enumeration of every
pointer vector. Compare all four masks. Keep the original F1 order
mixture and fail on underflow. Check that full-field controls reproduce
before reporting results.
