# T2 preregistration — order sensitivity on the mixed T1 target

## Frozen design

This extension fixes the [T1 experiment](SetTruthMethods.md) before T2
measurement. Use the same mixed set-history request, eight rows in input
order, four trajectories, two common scenarios, seed 20270111, all 28
unordered pairs and M-EP(1,0) with final concentration eight. Compile the
authorized synthetic projection once through the typed Rust research
entry. Its raw tables are solely for comparison. Preserve all conditional
likelihoods and prior weights. No fitting, adaptive choice of procedure,
retries based on results, changes of order to improve outcomes, or
observation-level exports. All results abstain.

The natural-order reference is the independent Python law over 4,140
canonical partitions times two scenarios. Check the typed exact partition
masses, both tails and their total against this oracle to absolute
error strictly below 1e-10. Run the existing structured VI reference once
on the same joint table, with its prior initialization, coordinate
tolerance and 128-iteration cap. Count this as one VI fit. VI costs and
limitations, including dependence on enumeration, carry over from T1.

Run these Rust kernels once each, in this order, through the common
unprivileged research binding.

1. Collapsed Gibbs
2. Partially collapsed Gibbs retaining the history index modulo two
3. Collapsed Gibbs with uniform split–merge
4. Auxiliary Gibbs retaining the latent history
5. Collapsed Gibbs with guided split–merge
6. Indexed collapsed Gibbs

Each uses four chains with 512 warmup and 1,024 retained sweeps per chain.
This is 24 chains, 36,864 total sweeps and 24,576 retained joint draws.
Start each method at seed 20270111 with 100 billion solver work units
and 512 MiB of reserved payload allowed. The same seed need not produce
coupled transitions. The guided kernel uses a fixed ring on the eight
natural row positions. This label-blind proposal control assigns 80%
anchor probability to the ring and 20% to all pairs, retaining positive
support everywhere. The ring is a proposal device without a scientific
claim about neighboring observations. All 28 pairs remain critical in
every method. Keep the existing scalar, scenario, pair, both range and
degenerate-quantile diagnostic vetoes. Record missing component counts.
Never substitute conditional estimates for observed joint draws.

## Paired SMC control

Use 24 independent child streams, numbered 0 through 23 from NumPy
SeedSequence(20270111).spawn(24), with default_rng. For each child,
initialize the same particle stream twice. Run natural order first,
then a permutation independently drawn without replacement within the
eight positions from default_rng(SeedSequence([20270111, 2, child])).
Accept the sampled order even if it recurs. No rejection or selection.
Use the same T1 SMC kernel on both sides. Each run has 1,024 particles,
eight observation steps and seven multinomial resampling stages. Each
arm therefore uses 196,608 particle updates. There are 48 runs total.
The first four natural runs also supply the T1 four-repetition mean.
They are **not** four extra runs. Report timing for each arm separately
from preparation and verification. Each permuted step moves the entire
row in every scenario. The input tables already encode all valid times,
sources and other covariates. No event time changes.

Return each partition to natural row order using the inverse permutation.
Relabel blocks by first occurrence, then map onto canonical support.
Check bijection and exact joint posterior equivariance to absolute error
strictly below 1e-10 for every order. The scenario index never changes.
The SMC law is approximate at fixed effort. The paired discrepancy
measures sensitivity of this estimator and its random tape, not a change
in the underlying posterior.

## Measures and statement limits

Report both pair tails, maximum and mean absolute co-reference error,
maximum absolute scenario error, maximum partition probability error,
partition and joint total variation, and block-count distribution total
variation against the natural-order oracle. Expose aggregate errors only.
For each SMC arm distinguish errors of the mean distribution from mean
run errors. For each error measure report the 24-run mean, sample
standard deviation, standard error and a descriptive two-sided Student
95% interval for the mean. Compute the same summaries for within-stream
differences (permuted minus natural) and direct discrepancies between
paired estimates. Preserve minimum particle ESS and surviving lineage
counts. These intervals describe Monte Carlo variability across the
fixed randomization scheme. They are approximate, unadjusted, and
provide no population, calibration, or model superiority guarantee.
Neither individual pairs nor particles are independent replicates.
A method's low marginal error need not imply accurate joint mass.

Single-worker budget is 600 seconds with one JSON line at most 256 KiB.
Solver times include the research binding, excluding downstream
diagnostics. Preparation, indexing, diagnostics and all comparisons
enter the total time. Report solver reservations separately from timing.
Failure to reproduce the target or meet a bound prevents a complete
report. T2 establishes no eligibility, receipt or publication right.
