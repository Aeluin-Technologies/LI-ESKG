# T5 · Sampling histories before partitioning their observations

The [complete-population comparison](SetTruthPopulationResults.md)
exposes both poor chain mixing and a limit on the representations.
Only the first is addressed here. Hold T1's scenarios, trajectories,
emissions and selected prior fixed. Compare two transition kernels
within each arm. No new distribution, default or publication policy
is selected. The [small oracle](SetTruthReseatingOracle.md) and
[population protocol](SetTruthReseatingScale.md) specify the comparisons.

## Conditional law

Use the [finite-support identity](IndependentProtocol.md) only at
zero discount for DP or M-EP, with concentration θ at final roster
size. Let s be the common scenario, π its tilted distribution of
histories, α_h = θπ_h, and f_ih the likelihood of report i given s
and history h. Conditional on the scenario, the joint weight of
a partition and its block histories, up to a common denominator, is

    product_B [α_{h(B)} (|B|−1)! product_{i in B} f_{i,h(B)}].

Fix the history z_i of each row. Only partitions refining these labels
are possible. Within history h, summing over the compatible partitions
of its m_h rows replaces the block factors by the rising factorial
(α_h)_{m_h}. This follows by seating one additional customer, with
total existing weight m_h and new-table weight α_h. Emissions are
constant in this sum. The history sequence therefore has conditional
mass proportional to

    product_h (α_h)_{m_h} product_i f_{i,z_i}.

## A sweep on the joint law

1. Given the previous partition, draw s using the ordinary scenario
   weights with block histories integrated out. Draw one history per
   block independently from its conditional distribution. These are
   the same block sums used in the existing auxiliary Gibbs update.
2. Forget the partition. In uniformly shuffled order remove each row
   i from its history and draw a replacement h with weights
   (m_{−i,h}+α_h) f_ih. The prior uses the original roster size
   throughout. Do not query or score the old partition during this step.
3. Given the final histories, draw the whole partition afresh. For
   each history keep a separate Ewens restaurant. In roster order,
   begin a fresh table with weight α_h or copy a uniformly chosen
   previous row of that history with total weight m_h so far. Allocate
   globally increasing block numbers on first use. Equal histories
   still allow multiple distinct identities.

Step 1 restores the joint conditional of scenario and histories.
Marginalizing the old partition leaves the correct law for step 2.
Each site update preserves that marginal, as does mixing the orders.
Step 3 restores exactly the discarded conditional. The resulting
kernel preserves the same posterior as indexed collapse in real
arithmetic. Finite strictly positive support permits every history
and every partition through a common history. This does not quantify
mixing time or numerical error. A multimodal scenario can remain
difficult even if tables are repeatedly redrawn.

## Estimands and limits

During a retained update of i, write p for its normalized history
weight at the current history h of query partner j. Ewens restriction
to these two observations gives the two conditional estimates

    link = p / (1 + α_h)
    separate = sum_{k != h} p_k + p α_h / (1 + α_h).

Compute separation directly. When h has maximal weight use the sum
of all other weights. Otherwise subtract its weight from the total,
which leaves at least the modal weight. Average both orientations
as in the existing chain summaries. Check the maximum conditional
estimate against the [T4 ceiling](SetTruthCeiling.md) plus 1e−10
in every oracle and population run. Each contribution is bounded
even before stationarity. This check does not apply to empirical
co-assignment frequencies. Use the indexed initial cluster widths
1 through 4 in chain order. These are posterior estimators once the
chain is stationary.
The diagnostic traces use the actual equal-weight sampled partitions.
Log scores integrate the scenario and histories. Field queries use
the joint scenario and partition draw and conditional block history
probabilities as in T1. Do not treat different estimators of the
same marginal as independent evidence.

Use the explicit Rust method `TrajectoryReseat` and the private
Python binding `general_truth_reseat_v1`. The ordinary router and
its exact small-roster path are unchanged. Keep all existing lease,
input pinning, budget, cancellation, outcome commitment, replay and
abstention requirements. Guides must be valid, but never filter
assignments. Retain the identity of the chosen transition in the
journal. A different method requires a separate scientific revision.
The Book admits at most 131,072 guides per request. The private
200,000-guide worker at 4,096 observations measures inference only.
It cannot issue a journal receipt for that workload.
The protocol excludes nonzero discount, literal urns, constraints
between blocks, and uncertain shared rates outside the scenario law.
The sampler uses finite precision and a deterministic pseudorandom
stream. A rare transition may be missed. Never interpret a constant
trace as a convergence certificate.
