# Working with a set-valued identity question

Use this opt-in model when a field can carry multiple valid options at
one instant. The [probability law](SetTruthProtocol.md) conditions on
a declared, finite set of plausible histories. An omitted history has
zero support. Resolve vocabulary gaps before fitting. Keep an unresolved
question when sources, chronology or support cannot be defended.

## Model a concrete question

Suppose an organization can operate in Nancy (0), Metz (1), or both.
Start with a field of width two. Freeze the place dictionary, the
time unit and the closed history list in the authorized design.
Three possible histories for that field are

```json
[
  {"versions":[{"since":0,"values":[[0]]}]},
  {"versions":[{"since":0,"values":[[0]]},{"since":15,"values":[[1]]}]},
  {"versions":[{"since":0,"values":[[0,1]]}]}
]
```

These histories belong to the `states` array of a
[Projection](../../crates/li-core/src/truth.rs). The third history
asserts coexistence within that hypothesis. Posterior mass split
between the first two expresses uncertainty between alternatives.
Include further histories when a permanent Metz site or a later
opening of a second site is possible. Duplicates are refused. For
single truth restrict every version to singleton sets.

For an observation at valid tick 18, `reports:[[1]]` is a checked report
of Metz. `reports:[[]]` is a checked absence of all options.
`reports:[null]` means no measurement. Retain contradictory reports
from two independent sources as distinct occurrences. Do not count
copied records as independent confirmations. Give each source an
observation-time sequence of instrument profiles. A common quality
shock can affect multiple fields of one row. Correlation between
reports requires explicit shared scenarios or a separate model.

Add a postal-code field using its own vocabulary. A feature such as
`{"at":18,"left":{"field":0,"value":1},"right":{"field":1,"value":3},"log_weight":0.7}`
tilts histories containing both indicators at that tick. Repeated
interactions add in log space. Check overlap and confounding before
fixing weights. The feature expresses association. Use the same
mechanism for author and affiliation, model and manufacturer, or
identifier and role. Freeze each relation's external vocabulary.
A change in a relationship cannot establish a legal merger.

## Inspect the proposed design before sampling

Given an authorized compiled `Law` and a pinned registry `Selection`,
call [`feasibility::pair_limit`](../../crates/li-inference/src/population/general/feasibility.rs).
This Rust check reads only the roster size and the normalized trajectory
masses in each scenario. It does not inspect a reference label. A valid
zero-discount EP or M-EP request returns a bound on every posterior
link marginal. For another valid population prior the check returns
`None`. An invalid profile is refused. Recompute the bound after every
design change, including a change of roster.

When `symmetric_binder_singletons()` is true, the conditional model
makes the all-singleton action uniquely optimal under unconstrained,
symmetric Binder loss. The check leaves the action to the decision
policy. A false result makes no assertion about the optimum. The
[assumptions](SetTruthCeiling.md) exclude extra block effects and
asymmetric costs from that conclusion. Never cap empirical samples
using the bound or change priors silently. The [population results](SetTruthPopulationResults.md)
show why both the concentration and the number of distinguishable
histories matter.

## Follow one revision in Rust

1. Pin `set_trajectory_v1`, the support, instrument versions and effective
   observations in the host's design. Include all negative reads and
   the complete order of immutable occurrence references. Keep private
   JSON under the existing 16 MiB ceiling. Select a registered partition
   prior separately. A new roster requires a fresh solve.
2. Build the [runtime plan](../../crates/li-runtime/src/research.rs) with
   sorted authorized pairs, fixed seed, budgets, operation and previous
   operation. Use the [router](../../crates/li-inference/src/population/general/truth.rs)
   for field assessments. It selects exact enumeration through eight
   rows, indexed collapse above 864 or above 256 with more guides than
   rows, guided split for the other guided designs, then partial collapse
   for a proper coarsening and full collapse otherwise. The host can pin
   other registered kernels for partition comparisons only.
3. Under an exclusive host lease call `Book::solve_sets`. The host
   extracts the approved projection, checks its input commitment,
   retains the full private run and receipt and advances its independent
   head. The library cannot provide durable storage or distributed
   exclusion on the host's behalf. Reconcile an uncertain commit before
   reopening the history.
4. To compare tick 18 with tick 10, authorize exactly one
   `Anchor { row, field: 0, earlier: 10 }` for that receipt through
   `Authority::allow_anchor`. This grant covers the **entire distribution
   over trajectories**, which may reveal other fields. It defaults to
   denial. Call `Book::assess_sets` with that anchor and the original plan.
   It verifies the chain, recomputes the original outcome and checks
   authorization again. Reserve room for the diagnostic in the original
   budget. The derivative has no receipt or publication capability.
   Keep the lease until protected use is complete.
5. For a correction recorded later, replace the occurrence with its
   new immutable revision in a new operation at a strictly later cut.
   Keep its valid tick and the instrument observation tick when only
   recording was wrong. Preserve the earlier snapshot. Use
   `Book::snapshot_at` for the event and knowledge cut and give the
   corresponding historical plan to `assess_sets`. Replaying an older
   request with the newer projection is rejected. The
   [runtime test](../../crates/li-runtime/tests/research.rs) exercises
   this sequence, including revocation and changed input denials.

## Read the result

Rust provides log probabilities of each history, and event/complement
log tails. A missing log tail denotes a structural zero. The private
Python adapter `licorne.general_truth_v1` accepts a JSON string and
returns ordinary tail probabilities with both directions checked.
See the [complete request and assertions](../../benchmarks/identity/general/test_truth.py).
This adapter expects data already authorized by the caller. It cannot
authenticate, recover or write a journal entry.

For the block containing the requested observation, distinguish
membership of each individual option, simultaneous membership,
a set difference between the two valid instants, and disagreement
with the report. These events can overlap. A positive disagreement
probability alone cannot identify the cause. The tie flag detects
equal observed likelihoods for competing sets at the queried instants.
A false flag provides no identification guarantee. The solver
propagates uncertainty through the partition and common source
scenario, even when two distinct entities have identical histories.

Keep unknowns unresolved. The [measured limits](SetTruthResults.md)
apply to the frozen experiments. A solver success, an estimator
ranking or a history close to probability one cannot publish a link.
