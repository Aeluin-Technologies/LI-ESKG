# T4 preregistration — bound on posterior co-assignment

Apply the [finite-support calculation](CollisionProtocol.md) to the
[set-valued population experiment](SetTruthPopulation.md) without
altering the model. The observed selection in T1 included no positive
pair at size 4,096. Use all pairs through sparse contingency counts.
These are the same inspected populations. All analyses are descriptive.

Both priors have zero discount. Set θ=n under M-EP(1,0) and θ=1 under
DP(1). For each scenario s, calculate the normalized probabilities
π(s,h) on trajectories h after the sparse log tilts, even when two
trajectories share a class. A block chooses its trajectory once. Given
the scenario and all row trajectories, the block partition within each
trajectory h follows the Ewens sampling formula with concentration
θπ(s,h). To see this, collect the factors θπ(s,h) per occupied block
and (size−1)! per block. Conditional on the assignments the emission
terms are common to every compatible partition. Different trajectories
cannot share a block. For two rows with the same trajectory, consistency
of the conditional Ewens law gives probability 1/(1+θπ(s,h)) of sharing
a block. This conditional argument does not require independence
between pairs or projectivity of the M-EP prior on a changing roster.

Consequently any exact posterior link probability is at most
`1/(1+θ min π)`. So is its average over any fixed nonempty subset of
true pairs, including each entity-size stratum. A finite chain estimate
can exceed that ceiling. Do not truncate it. For equal-weight Binder
loss a ceiling below 1/2 makes the all-singleton partition uniquely
optimal over the full space of decisions, since every co-assignment
strictly increases posterior expected loss. This implication is
conditional on this law and these costs. It cannot authorize action.
A ceiling above 1/2 gives no converse guarantee.

Independently reconstruct the normalized base with the Python
membership logic from the [T1 oracle](../../benchmarks/identity/general/truth_oracle.py)
on the declared states and no report rows. Test on a small typed
projection against the Rust reference under each prior, verify all
exact pair marginals below the ceiling within 1e−10 and include an
all-missing singleton-trajectory case attaining equality. Refuse an
unknown selection or invalid numerical support. Only the concentration,
minimum mass and ceiling are exported. No new model fitting or choice
of hyperparameter follows from these checks.
