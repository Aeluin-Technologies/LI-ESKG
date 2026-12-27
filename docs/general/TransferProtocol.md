# K5 · Transfer of continuous source learning to verified groups

Prospective follow-up to 88c5a74. [K4](ContinuousResults.md) changed
the support of a rate prior in a synthetic experiment with known Q.
Test the same change on arbitrary verified training groups with the
[K3](SourceResolutionProtocol.md) splits and observation laws. Retain
both choices of partial field, M-EP(1,0) at θ=n and the cut update
for collective comparisons. No tuning on evaluation labels, selection
of a field, default, provider, authority, publication or linkage.
The two priors are competing hypotheses. Retain K3 and all vetoes.

## Verified training law

Hold the A-only joint dictionary and projected masses fixed. Conditional
on a canonical training membership T, integrate each entity once in
the nested channel at c=1/2. For fine key h with coarse parent a and
source rate f, its emission ratio to Q for latent key k is

    r = (1−f)/2 + (1−f) I[parent(k)=a]/(2q_a) + f I[k=h]/q_h.

Training evidence relative to independent Q is the product over groups
of the Q expectation of the product of their emissions. One hierarchy
is shared across all groups. Compute in logs with positive products,
using the all-redraw base, positive increments for matching parents,
then increments for matching fine keys. This accounts for all omitted
states. A singleton integrates to one. No pair expansion of a group.
Validate the independent Q factor for the complete projected reports.

Write w for the Beta(3/2,3/2) density. The K4 rate prior density is

    2 w(u) w(v) ((1−u)(1−v)+uv).

Indeed each reflected conditional beta density is either twice the
rate or twice its complement times w. The factor and likelihood are
polynomials of degree at most t_s+1 in source s, where t_s is the
number of training reports of that source. Through degree two per
variable the Gauss–Jacobi tensor rule with ceil((t_s+4)/2) nodes is
exact in exact arithmetic. Round this order up to even, minimum
eight. Check the log evidence, both means, second moments, covariance
and cross moment against the rule with eight extra points per axis
to absolute tolerance 1e−10. Report posterior standard deviations
using centered sums. A numerical quadrature measure for polynomial
moments is not a continuous CDF. No empirical recovery or interval
coverage claim on real data.

## Collective propagation and controls

For efficiency define two explicit finite distributions computed from
the lower-order T quadrature measure alone. For each marginal bisect
the sorted occupied interval at its conditional mean recursively,
sending ties left and leaving one-node intervals intact. At depths two
and three form all products of intervals. Replace each nonempty
rectangle with its conditional mean vector and retain its total
mass. Use log weights. When U contains only one source collapse the
other coordinate into one interval. The result uses at most 16 and
64 atoms, respectively. All choices precede U scoring.

Both discretizations preserve means. The difference between the
uncompressed covariance matrix and the covariance of cell centroids
is the expected within-cell covariance. Verify this identity, positive
semidefiniteness up to 1e−10 and nonincreasing residual trace on
refinement. Report each residual and absolute differences of fitted
link probabilities, both log tails and losses between resolutions.
These are different finite approximations to a modular prediction.
The checks imply neither exact continuous roster inference nor a
bound on predictive error. Never choose a resolution by these results.

At each centroid evaluate the existing Rust complete-roster elimination
with unrestricted partitions, all masks and both tails, using a private
versioned opt-in rate interface. Integrate predictions against T
weights alone. No U evidence updates these weights. The primary
comparison is depth three versus the K3 four-cell cut with the same
field. Include a point fit using posterior means. No averaging across
fields or priors. Keep all conditional probabilities strictly positive.

To isolate the effect of the remaining reports compare each collective
prediction with the same cut mixture using only the two reports of a
query. For fixed source rates the same-entity likelihood ratio R is

    (1−g_s g_t) + (g_s g_t−f_s f_t) A + f_s f_t F,

with g=(1+f)/2 and K3 normalized agreement kernels A,F. The two
posterior tails are R/(n+R) and n/(n+R) since prior odds are 1/n
at this roster size. Use this same θ for the restricted comparison.
Do not score incompatible pair events as a partition probability.
Also estimate the distinct exact pair posterior integrating likelihoods
before applying Bayes to the pair. It uses E[R] from the uncompressed
K4 moments. This estimate updates rate uncertainty with the two
reports. Never call it a cut update or a joint partition.

Per field retain two external controls (training prevalence and
Splink), K3 cut global and pair, K5 depth-two global and pair,
depth-three global and pair, mean global and integrated pair. Report
Brier, log loss, ECE, slope, AP and risk-coverage. Paired contrasts
for both losses compare each global mixture with its own pair
restriction, depth three with K3 and with mean and depth two,
depth-three pair with K3 pair and integrated pair, and depth-three
global with Splink at 1, 1.02 and 1.05. Report the same tests against
Splink for the exact integrated pair separately. Use the same 2,000
paired fixed-fit entity draws per contrast, preserving all valid
denominators. Report every comparison including pointwise failures.
No simultaneous claim, risk guarantee or release.

## Populations

Reconstruct all twelve K3 frames. Verify the pinned archive chain,
membership denominators, both external controls and K3 cut scores
and intervals, plus all K3 cell training ratios against independent
evaluation. Reuse the same streams. These frames have been inspected.
Also reserve a fourth frame each on Abt–Buy, Amazon–Google and
DBLP–ACM with the existing component-preserving remaining sampler
and seed 20270109, excluding training and all three previous frames.
Use bootstrap stream 400 plus the dataset index in DOMAINS.
Keep the same training, anchor and projections. Validate all earlier
component exclusions and closure before admission. Do not retry
seeds or substitute populations if support fails. Report any refusal.
These frames share training folds and benchmark sources. They test
transfer within those datasets, not independent domains. Reference
closure is an assumption on cross-file data.

## Verification and boundaries

Before any panel scoring run a failing behavior test then implementation
and independent checks. Preserve K2 and K3 admission, v1/v2 outputs,
quotas, cancellation and authorization assumptions. Accept only finite
interior rates in [1e−8,1−1e−8], fixed c=1/2 and the same roster caps.
Require closed objects, no external authority and no caller-selected
weights. Compare explicit rates with all four original cells. Pin
the proposal to a private study, without any production receipt.

For small groups expand independent finite Q and sum canonical
partitions exhaustively through eight reports. Use at least the 14
K2 cases, including missingness, rare keys and unobserved background.
Check emission and prior normalization, T moments against independent
quadrature with reflected beta weights, arbitrary fixed-rate log
evidences, both log tails and projected mixtures to 1e−10. Check the
pair-only formula, translation of the K4 verified-pairs case, source
reversal and permutation invariance. Compare any numerical identity
on the same finite distribution. Include invalid inputs, cutoff
tests, quota refusal and cancellation.

Use only pinned Linux BuildBuddy without test caching. Keep the 16 MiB
request, 32 MiB response, native reservations per solve, a fixed
maximum 85 calls per field (4 K3, one mean, 16 and 64 centroids),
at most four concurrent native calls and no unbounded task queue.
Cap nodes per marginal at 266 and apply bounded batch reductions.
Audit numerical drops including division. Require verified guest
sizing for panel studies. Keep T memberships, observations, arbitrary
rates, all individual predictions and cell details private. Archive
only finite aggregates up to 256 KiB with revision, tree and hashes.
Withhold on nonfinite results, absent required tails, failed
identities or missing controls. Preserve abstention independently
of every scientific or execution outcome.

## Conditions incorporated before implementation

Apply both independent reviews [of the mathematics](MathTransfer.md)
and [of the boundary](SecurityTransfer.md) in full. Preserve the
preceding proposal including its final newline for the review digest.
Use serial native calls from the main thread. v3 returns fixed-rate
predictions including the saturated case with no structural claim.
v2 continues refusing the latter and v1 remains the reference.
Never pass training memberships to inference as U assignments.
Verify the independent T log ratios at every native call. For
the four controls additionally compare both K3 cell evidences,
reservations and drop counts on existing frames. Above and below
the wire keep aggregate output private. Posterior means and moments
are summaries, never export raw quadrature atoms or native tables.

Check the covariance decomposition, both residuals and their PSD
difference. For each discrete cut mixture check its own restricted
pair prediction is no higher than its integrated pair prediction by
concavity of R/(n+R), allowing 1e−10 for roundoff. No bound compares
different compressions. Stabilize the coefficients at large rates
with positive expansions. The two depth-three pair contrasts change
both the rate measure and either the prior or feedback. The global
prior comparison also changes approximation. No single-cause or
universal improvement claim follows.

Freeze ten fits and fourteen contrasts per field as listed above,
with three global-minus-pair comparisons (excluding the mean), three
additional global, two additional pair and six against Splink.
Verify both direct tails in each comparison. For fourth frames,
only shortage after the four disjoint prior populations are checked,
including absence of either outcome, permits a recorded support
refusal. All other errors fail the study. No evaluation label affects
either rate support or projection choice.
