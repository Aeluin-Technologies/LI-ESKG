# T5 preregistration — trajectory Gibbs and complete reseating

## Fixed target and execution

Reuse [the mixed T1 request](SetTruthProtocol.md) in natural order without
fitting or guide selection. The eight observations, four histories, two
scenarios, two fields, all 28 pairs and anchor (row 7, field 0, earlier
valid instant 3) stay identical. Compare M-EP(1,0) at final concentration
8 and DP(1) at concentration 1 under the custom partition profile.
Run M-EP then DP. The seed 20270111, four contiguous chains of 512
warmup and 1,024 retained sweeps, work limit 100 billion and solver
reservation limit 512 MiB match [T2](SetTruthComparison.md). Each arm
has one typed exact T1 solve and one trajectory reseating solve.
Across the two arms there are eight sampled chains, 12,288 sweeps and
8,192 retained joint draws. Repeated partitions retain multiplicity.
The same seed does not align draws across different priors.

## Two exact sums

The first calculation uses the [T1 block integrals](SetTruthMethods.md)
and all 4,140 canonical partitions per scenario. For a partition with k
blocks use the normalized zero-discount exchangeable prior

    Gamma(theta) / Gamma(theta+n) × theta^k × product_B Gamma(|B|).

T1's reference table uses theta=n. Reweight by the complete ratio of
these priors, including constants, to recover absolute evidence at
theta=1. Use independently reconstructed emissions and tilted trajectory
probabilities from the Python T1 channel calculation. Check the Rust
exact evidence, partition masses, histories, anchor events and both
coassignment tails against the independent values.

The second sum eliminates partitions. For each scenario s enumerate
every ordered assignment z of four histories to the eight rows. Let
alpha_h = theta pi_s(h), and N_h count assignments to history h.
Integrating the random categorical probabilities gives the sequence
mass below. A multinomial coefficient would count the permutations a
second time.

    P(z|s) = Gamma(theta)/Gamma(theta+n)
             × product_h Gamma(alpha_h+N_h)/Gamma(alpha_h).

Multiply by the scenario probability once and the product of observed
row emissions for z. Normalize jointly over the 2 × 65,536 cells.
The partition conditional on these assignments factors by history.
Distinct histories imply separation. In the same history h the joined
probability is 1/(1+alpha_h) and the separate probability is
alpha_h/(1+alpha_h). Sum the two tails independently. Recover the
anchor's history directly from the assigned value of row 7.
Check prior totals, absolute log evidence, scenario probabilities, both
pair tails and anchor marginals against the partition enumeration.
Use strict absolute error below 1e-10 for deterministic identities.
The [T4 ceiling](SetTruthCeiling.md) applies to exact probabilities
and T5's conditional estimates. An empirical frequency of sampled
links can exceed the ceiling. Neither check certifies convergence.

## Sampling and vetoes

The tested transition jointly refreshes the scenario and occupied block
histories given the current partition. It then integrates out the tables
and updates the row histories in random order given the other histories
and scenario. Restore a complete partition via independent Ewens laws
within histories. At each endpoint update i the reported pair estimate
uses the conditional probability of choosing the other endpoint's
history h, divided by 1+alpha_h. Both orientations contribute, and the
separate tail is evaluated directly. These conditional estimates have
different variance from indicators computed on retained tables. The
raw history transitions are private, so the oracle compares the reported
means with the exact unconditional tails, without claiming a pathwise
check of the sampler's intermediate moves.

Use the retained paired scenarios and canonical partitions to recompute
the anchor posterior. Within each draw, condition the block trajectory
on every row in the anchor block and its sampled scenario. Average over
draws before deriving membership, cardinality above one, change and
observed disagreement. Compare this reconstruction to the sampler's
anchor output at the deterministic tolerance. Report sample versus
exact anchor errors separately. Never enforce a deterministic tolerance
on Monte Carlo deviations.

Retain [T2](SetTruthComparison.md) comparisons for both empirical pair
tails, scenario probabilities, block counts, partitions and the joint
distribution. Compare reported pair estimates separately. Verify
the centered partition target scores up to a common constant. Keep the
original critical-pair designation for all 28 world indicators, three
scalar traces and two scenario indicators. Preserve rank and folded
split R-hat, bulk and tail ESS, mean MCSE, both chain ranges and all
undefined-component vetoes. A failed or degenerate trace leaves the
scientific assessment indeterminate even if exact checks succeed.
Report aggregate counts, errors, checks, timing and solver reservations
only. A single worker emits one finite private JSON line below 256 KiB,
protocol T5_oracle, eligible=false, abstain=true, publication=false.
Keep fixture tests outside the measurement counts. This comparison
cannot establish scalable mixing, real-world calibration or an identity
decision.
