# X2 — Global minimization on sampled partitions

Prospective follow-up to [X1](SubsetProtocol.md) on 04a9602 after the
X1 results. Of 500 method-by-roster comparisons the restricted search
missed an exact Binder optimum in 350. Test an explicit alternative
on fresh populations. Keep the law, sampler, draws, diagnostics and
losses unchanged. No alteration to `general_decide`, ordinary dispatch,
approvals, publication or prior choices. Both arms abstain.

## Experimental decision procedure

On a complete 2–12 row population take D from 1 through 8,192
equal-weight draws with repetition. Compute empirical block inclusion
mass as the number of draws containing B as a whole block divided by D.
This is the probability of inclusion under the empirical joint law.
In particular the sum over blocks containing i equals one. Unvisited
blocks have structural zero empirical mass. Use the same nonnegative
X1 loss decomposition and anchored two-best minimization over **all**
action partitions, including unobserved ones. Allow zero empirical
loss terms. Keep positivity requirements in the X1 posterior calculation.
Minimizing over the larger set cannot increase *empirical* risk. Risks
under the true posterior can increase because the new action was also
selected using a finite sample. Measure this difference explicitly.

Store an anchored best-block backpointer at each mask. Return one canonical
partition only if second minus first exceeds 1e-12. Verify its recovered
risk within 1e-10. Otherwise omit labels. Supply minimum and runner-up for
Binder, asymmetric Binder and normalized VI. No MAP change. No backpointer
can confer authority. Use a separate closed private research interface
`general_sample_risk_v1` accepting canonical draw labels, explicit costs
in [0.001,1000], and solver work and byte allowances. These draws are
unverified. Return private origin, abstention and publication denial.
The host owns access and downstream fencing.

Validate all labels, lengths and costs before bit operations or allocation.
Retain existing input and compiler-independent wire limits. Enforce
16 KiB on both output passes. For M=2^n reserve 128 M² + 256(n+1)3^n +
128 n(D+1) + 65,536 work and 1,024 M + 512(D+1) + 262,144 bytes, using
the same absolute ceilings as X1. Include input validation, counting,
loss and decision tables, recovered labels and rescoring. Poll cancellation
before and after each phase and throughout traversals. Never release partial
results. No raw draws or proposed identities in reports.

## Controls before evaluation

Cross-check with direct empirical losses over all canonical action
partitions at n=2 through 8, including repeated draws, exact ties,
a degenerate single-world posterior, order invariance, asymmetric costs,
invalid inputs, budget, cancellation and closed wire checks. Require
strict absolute errors below 1e-10. Keep both X1 oracles passing.

## Validation design

Generate 100 new rosters exactly as X1 with the seed prefix
"20270102/X2/{index}/" for both independent purposes. Use NumPy
default_rng(20270102) for 2,000 paired multinomial whole-roster resamples.
Run all five samplers under identical X1 settings. Reapply the full X1
diagnostics and retain the veto. Compare the existing restricted decision
and X2 on the **same retained worlds** and costs (2 for false merges,
1 for false splits). Check global empirical minima against restricted
minima and independently rescore both unique actions by direct loss over
the draws. Use X1 to score the chosen actions under the exact law.

For each method and loss, report both unique denominators, both tied,
only one tied and both unique. On jointly unique choices report mean
excess risk over the exact optimum for each arm, paired exact-risk
difference (global minus restricted), empirical difference, better,
worse and equal outcomes with tolerance 1e-10 and the number of global
choices outside the restricted set. Distinguish an optimum absent from
the set from a finite-draw ranking error. Use pointwise 95% intervals
for means with recomputed denominators. Omit empty resamples and
withhold intervals with fewer than 1,900 valid draws. Report the risk
of each unique arm separately even when the other abstains on a tie.
A tie is never broken. No comparison across different conditioning
events. No winner selection, convergence, transfer or deployment claim.
A missing run or invalid comparison fails the study.

## Binding clarifications before implementation

Adopt both [mathematical](MathSampleRisk.md) and [boundary](SecuritySampleRisk.md)
conditions. Compute integer counts including repetitions and check incident
and total counts. Use these integer-valued masses directly in binary64
block sums, scaling by D only after accumulation. Keep count products
below 2^53. Check replication, extreme costs and unobserved optima.
Each recovered block must contain the least uncovered row.

Score the union of the five restricted sets and global choices under X1
(at most 345 actions). Compute restricted search regret on all rosters.
On joint uniqueness compare it with restricted ranking regret and global
regret on that same mask. Verify their signed difference and enforce
agreement whenever the unique global choice belongs to the restricted
set. Count restricted-only and global-only ties separately. The exact
minimum over the restricted set determines whether an exact optimum
is absent, independently of whether a global empirical choice lies
outside the set. Keep both vetoes and report only aggregate results.
