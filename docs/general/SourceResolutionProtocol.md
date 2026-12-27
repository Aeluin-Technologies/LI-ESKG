# K3 · Identifying source retention and measuring sensitivity

Prospective follow-up to 7a9baa7 and its post hoc symmetry check.
Keep [K2](NestedProtocol.md), the complete two-source grid
LL,LH,HL,HH in this fixed order, c=1/2, M-EP(1,0) on U with θ=n,
and prior (5,3,3,5)/16. L=1/4 and H=3/4. The dictionary Q is fitted
on A only, then held fixed. This is a private study, with mandatory
abstention, no new default, provider, publication or receipt. Retain
all previous gates including the source recovery and calibration
criteria. No general MNAR, temporal, precision or source transfer claim.

## Which experiments distinguish which rates?

Write A(x,y) for the indicator of equal coarse keys divided by their
common Q mass on agreement, zero otherwise. Use F for the fine keys.
Composition integrates over Q. AA=A, FF=F and FA=AF=A by nesting.
Set g_s=c+(1−c)f_s. The single-report ratio is
1 + g_s(A−1) + f_s(F−A). For two reports from the same entity
the joint mass divided by Q(x)Q(y) is

    1 + g_s g_t (A−1) + f_s f_t (F−A).

This follows by composing kernels. The two centered terms are
orthogonal projections. If the fine projection is nonconstant at least
one is nonzero. Each of the two product coefficients is strictly ordered
over LL, mixed and HH on this grid. Hence a pair from source s alone
distinguishes f_s. A cross pair distinguishes the unordered rates.
A singleton has ratio one. These statements compare distributions
over possible reports, not the realized likelihoods at a particular x.

For labelled training groups T mark 00, 01 and 11 if that source pair
occurs together in any group, using a single pass over membership.
For U record the same marks on its complete roster without labels.
The marginal of a pair fixed before observing the roster has the
two excess terms divided by n+1 under the specified prior, so the
same distinction applies. Combine marks by union for T+U, never
forming pairs between T and U. For either stage use these exact
equivalence classes of cells, indexed in the order above.

| Marks | Design resolution | Class labels |
| --- | --- | --- |
| None | no rates | 0000 |
| 00 only | source 0 only | 0011 |
| 11 only | source 1 only | 0101 |
| 01 only | unordered | 0112 |
| Any two or three | ordered | 0123 |

The pair marginals prove separation across classes. To prove equality
within classes, no marks means singleton factors only. With just one
within-source mark the other source has only singleton factors or
is absent. With only 01, T consists of singleton or cross-pair groups
and a contributing U can only have two observations, one per source.
In particular higher-order factors cannot hide an ordering signal in
the unresolved cases. These equivalences are conditional on exogenous
source labels, known nonconstant Q, the exact four cells and the given
labelled or unlabelled design. A conditional sampling scheme, a
different partition law or unknown support can change the result.
Structural resolution grants neither adequate information nor reliable
estimates from finite data. No direction should be claimed for a
partially resolved stage.

## Reporting uncertainty without selecting a rate

Use only the four K2 cell predictions. Let t_i and u_i be training
and prediction log evidence ratios and P_i the co-reference law
given U under cell i. Compare

* joint, which weights P_i with exp(t_i+u_i) times the prior,
* cut, which uses exp(t_i) times the prior and deliberately prevents
  U from changing the rate weights. This modular sensitivity analysis
  is a different estimand. Both methods still use all U reports
  within each cell.

Normalize both tails in log space separately. For each stage report
the four normalized log weights, both means, the mean difference
f0−f1, the HL versus LH log odds and the total variation between
the two weight vectors. Include the same log odds from U alone.
Compare log evidences inside each structural class with tolerance
1e−10. Never infer structural identification from a numerical gap.

For sensitivity, fix total **prior** mass of each equivalence class
of the T design to its hierarchical value. Permit all redistributions
inside classes, including zero, independent across classes. For both
updates compute sharp bounds on posterior means of f0, f1, f0−f1
and individual pair probabilities. A posterior mean is a ratio of
linear forms with positive denominator. For any convex combination
of vertices the ratio is a convex combination of vertex ratios
reweighted by their denominators. Thus evaluate the at most four
vertices assigning the whole class mass to one member per class.
The ordinary four-cell update must lie inside these ranges within
1e−10. Compute ranges before seeing U labels. Report aggregate maximum
and mean pair widths over all admissible queries, and the maximum
absolute change of point probability between the two updates.
A zero width for ordered T is tautological. These ranges are conditional
sensitivity bounds, without frequentist coverage or permission to
choose a different prior.

## Pre-scoring checks

Add a Rust diagnostic for the four cells to the validated private
solver and a versioned opt-in binding. Preserve v1. Reject other cells
and withhold if nonconstant support cannot be established. Accept
two represented fine keys of positive mass or one with Q mass below
1−1e−12, conditional on correct supplied masses. Host owns Q,
authorization, provenance, splits and confidentiality. Keep K2
reservations, polling and limits, validated labels and closed schema.
Derive resolution from inputs inside the solver, never from a supplied
claim. Include both resolutions in each checked output. Check them
independently in the study host. No U labels, individual predictions,
field strings, externally chosen weights or authority fields in the
request. No new path for identity decisions.

Independently compare the equivalence classes with full report
distributions on small T and U experiments, including coarse-only,
fine-only and genuinely nested channels. Include all source patterns
and T partitions for sizes 2 through 4, U mixtures over all canonical
partitions and cross-stage combinations. Test source reversal and
relabelling. On finite K2 oracle cases through eight rows check
joint and cut tails, log odds, moments and sharp ranges against
independent latent and partition sums and a direct prior grid including
all vertices and midpoints. Require all discrepancies below 1e−10.
Check malformed data, quotas, cancellation and substitution. Require
a green BuildBuddy gate before measuring recovery or panel effects.

## Verified-pair simulation

Fix a four-key categorical Q=(1,3,2,2)/8 with parents (0,0,1,1).
Each true grid cell gets 1,000 independent repetitions per design.
Seed NumPy with [20261230, cell index, design index] in grid order
and design order cross then repeated. Compare 2m disjoint verified
cross pairs against m verified pairs per source. Each entity supplies
exactly two reports. Use m=1,4,16,64,128 as nested prefixes of a
single repetition. Keep two independent streams of 128 entities per
repetition, all reports drawn via explicit finite latent states and
the normalized emission kernel. Cross uses sources (0,1) in each
stream, repeated uses (0,0) then (1,1). Fit using only the verified
pair likelihoods, with the same prior and known Q. Check the first
repetition of each setting against the Rust T evidence and design.
Evaluate the exact grid law with a finite categorical reference.

Report separately by truth and sample size the two posterior mean
biases, RMSE, average posterior standard deviations, absolute biases
divided by the empirical SD of posterior means (undefined at zero),
and empirical coverage of equal-tail 95% discrete credible intervals.
Track mean posterior mass of the true cell. For mixed truths, report
strict mean-order hits and ties with tolerance 1e−10. Do not treat
tie-breaking as recovery. Check recovery thresholds without excluding
overcoverage or undefined estimates. Cross pairs identify only
unordered rates. No extra labels, error flags, tuned support or
latent values for the fit.

## Real-frame comparison

Reproduce the twelve already inspected K2 frames with the same
A/T/U split, source and field labels, query set, hierarchy, worker
checks, and stream. Verify pinned K2 cell evidences, hierarchical
weights, both comparator scores and intervals (including Splink) to
1e−10. Use eight Rust calls per frame across both projections.
For each projection subtract joint from cut, then compare cut with
Splink at factors 1, 1.02 and 1.05. Use all 2,000 paired fixed-fit
entity draws per loss and contrast. Report all fits and losses, ECE,
slopes, AP and risk-coverage. Stop on missing controls, nonfinite
losses, dropped draws or inconsistent ranges. Keep counts of
underflows in the Rust cells and weight computations. Keep only
bounded aggregates. These are pointwise checks on reused frames.
They cannot support model selection, independent calibration,
four-domain acceptance or automatic linkage.

## Binding review amendments

Apply the [mathematical](MathSourceResolution.md) and
[boundary](SecuritySourceResolution.md) conditions. Preserve all
14 K2 oracle cases. The saturated one-key case must pass v1 and be
refused in v2. Carry out full bounds checks on the other 13 and add
explicit none and unordered fixtures. Verify equality for t, u and
t+u in T, U and union classes separately. Keep the 16 MiB request,
32 MiB reply, solver quotas and checks. The extra linear pass fits
the fixed overhead. The two resolutions reported for the updates
are T and union, and the U resolution is also retained. Keep all
three confidential. They can disclose whether same-source reports
share a verified group. Never export group composition or row-level
quantities. Retain at most one projection's cell fits and compute
vertices one at a time. Preserve both tails when integrating.
Require finite outputs, positive tails, independent quota and
class checks, fixed 256 KiB records and privacy-safe failures.

For recovery use the sample standard deviation (ddof 1) and the
smallest grid value whose cumulative posterior reaches each of
0.025 and 0.975. Score inclusively. Test 90–98% coverage per
source for each fixed design, m and truth, with standardized absolute
bias median over its two source rates below 0.15. Never claim
directional recovery on the cross design. A zero denominator gives
an undefined bias, which withholds qualification. The simulation
bridge uses two additional fixed synthetic U records with fine
keys 0 and 1 from sources 0 and 1, remapped after T in canonical
order. No U quantity contributes to recovery. Eight calls per real
frame use K2 controls at 418c061 and the pinned K1/F4 chain.
Require eight contrasts per panel for both losses. The K3 joint update is
K2 hierarchical, distinct from the K2 cell named joint with c=0.
The two freshly computed external controls are prevalence and
Splink. Also reproduce both K2 hierarchical fits, their full scores
and intervals. The pinned K1 fixed33 score and interval are checked
through the archive chain only. Check both log tails in the oracle.
For the cross-only design require equal means and mixed-cell
posterior probabilities at most 1/2 up to 1e−10. Report sharp
coordinatewise bounds only. Different coordinates may attain their
extrema at different priors.
