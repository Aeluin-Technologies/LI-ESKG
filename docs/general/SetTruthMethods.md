# Finite set-history inference controls

This study measures inference error on a fixed, authorized synthetic
projection. The intervention changes the inference method while preserving
the likelihood, ordered roster, candidate-independent partition support,
prior and queried events. The [protocol](SetTruthProtocol.md) fixes the
mixed example at eight reports, two fields, four histories, two common
scenarios and seed 20270111. There is no model selection or fitting on
these reports. The scientific function accepts two to eight reports, three
to 64 histories, one to four scenarios and a nonempty sorted list of
unique unordered pairs. Its strictly positive finite input tables describe
a precompiled law. The tables alone cannot prove channel normalization,
authorization, temporal completeness or custody.

## Common target

Let s index the global scenario, h the trajectory of an entity and B a
block. Given s, block trajectories are independent even when two entities
have equal values. Row emissions are conditionally independent given
the scenario and their block history. They already integrate the common
row shock over the product of fields. No field or source is rescored in
this comparison.

    F_s(B) = sum_h prior_s(h) exp(sum_{i in B} log_mass_s(i,h))
    F_s(empty) = 1
    prior(P) = Gamma(n) / Gamma(2n) × product_{B in P} n Gamma(|B|)
    J(s,P) = weight(s) prior(P) product_{B in P} F_s(B)

The prior is M-EP with lambda one, discount zero and fixed final
concentration n. The posterior is J normalized over both indices. A
single scenario weight applies across all blocks. The Python oracle
enumerates all canonical partitions (4,140 at eight rows), computes
the subset integrals in log space and verifies prior normalization.
Row centering uses the maximum over every scenario and trajectory.
Restore the common offset in absolute log evidence and the ELBO.
Reject unsupported numerical scales instead of dropping a positive
categorical mass. Independently compare Rust's enumerated world list,
every partition mass and both tails of every requested event. The
absolute maximum error must be strictly below 1e-10. Rust's exact
report exposes marginalized partition masses. The joint scenario
distribution for this control is available from the Python oracle only.

## Approximation controls

* **Structured VI** keeps an unrestricted categorical factor over
  partitions, independent of the global scenario factor. Initialize the
  scenario factor to the declared weights. Update the partition factor
  by softmax of the scenario expectation of log J, then update the
  scenario factor by softmax of the partition expectation of log J.
  The history sums are exact within each block. Stop at a maximum
  absolute scenario-coordinate change of 1e-12 or after 128 full
  iterations. Report the residual and the difference between log
  evidence and the ELBO, which equals reverse KL on this finite joint
  support up to rounding. Tiny negative gaps within tolerance are
  reported as zero. A coordinate fixed point can be local. The method
  requires enumeration and cannot establish scalability of VI or SVI.
* **Sequential Monte Carlo** starts each particle with a single draw
  of s from its prior. Given the first i reports, draw one of n+i
  equally likely tickets. The n birth tickets create a singleton. Each
  remaining ticket joins the corresponding previous report's block.
  This proposal is the prior predictive for the restriction of the
  final fixed-n law, so the prior and proposal terms cancel. Weight
  by F_s(B plus the next report) / F_s(B), taking B empty for a
  birth. Multinomially resample complete particles, including s,
  after every report except the last. Retain the final normalized
  weights. Use four independent streams spawned from NumPy SeedSequence
  with 1,024 particles each. Report each repetition's errors, minimum
  inverse sum of squared normalized weights and distinct surviving
  initial ancestors. The aggregate distribution averages the four
  normalized final distributions. A high particle ESS can coexist
  with lost lineages. This proposal has no rejuvenation, and finite
  particle errors can depend on row order.
* **Rust MCMC** runs collapsed Gibbs, partially collapsed Gibbs and
  collapsed Gibbs with one uniform-anchor split or merge per sweep.
  The partial kernel retains the trajectory index modulo two, a
  predeclared coarsening with no inferred scientific meaning. All
  three use four chains, 512 warmup and 1,024 retained sweeps per
  chain, the same seed and no guides. Each retained scenario and
  partition form one paired draw. Count every repetition. Conditional
  pair estimates are separately labeled variance-reduction diagnostics.
  Standard [diagnostic vetoes](Protocol.md) apply to all monitored
  pairs as critical, scalar traces and scenario occupancy. Aggregate
  the worst available rank and folded split R-hat, bulk and tail ESS,
  and mean MCSE, alongside availability counts and both chain ranges.
  A constant binary quantile transform can preclude tail ESS.
  Missing components keep their veto even if the remaining values
  are favorable. Neither acceptance counts nor low marginal error
  certify mixing.

## Reading the aggregate report

For every approximation compare the mean co-reference probability,
mean and maximum absolute co-reference errors, maximum absolute
complement error, maximum scenario mass error and total variation
over the full partition × scenario distribution. Both event tails sum
disjoint worlds. A sparse empirical distribution can have high joint
total variation even when pair estimates are close. Runs expose
aggregate quantities only. Every result abstains and blocks publication.

Elapsed seconds use a monotonic wall clock. The Python exact timing
includes subset preparation shared by VI and SMC. Their incremental
timings include error summaries. Rust timings include binding and JSON
costs and exclude downstream diagnostics. Work metrics describe different
units. The VI count charges both coordinate products and the objective
per cell. SMC counts particle updates and resampling stages per run.
Rust reports admission units and reserved payload bytes. These figures
do not establish equal compute, peak process memory, scale throughput,
held-out calibration, recovery of the latent truth or a preferred
method. Separate statistical and scale experiments remain necessary.
