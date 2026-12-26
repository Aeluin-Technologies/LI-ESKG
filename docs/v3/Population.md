# LI-ESKG v3 addendum — one question per authorized population

This delta starts at dc75510407222aea2023fed048cb976ed6b8c3f5.
Keep the [registry](../v2/Partition-Registry.md), v1 receipts, v2 evidence
profiles, bounded oracle, ordered study, reference systems and permission
checks. No ambient family, new production dependency, merger or migration.
Multi-file and event-time models remain unavailable. Every new route is
experimental. Qualification measures errors and can reject a model.

## Global target and execution

One operation fixes n authorized occurrences, their order, training pins,
one versioned prior, a sparse set of measured pairs, finite background b
and explicit solver budget. For a partition with block sizes s, add to its
log prior b times the sum of choose(s,2), plus the sum of (direct energy
minus b) over measured pairs joined by the partition. No scoring a second
time, including for multi-provider hits. Missing edges have finite energy.
The partition includes all n rows even if all are isolated. A materialized
identity is historical evidence of a prior assignment only. Its identifier
does not constrain a new world.

[Collective ER](https://linqs.org/assets/resources/bhattacharya-aaai07.pdf)
motivates revisiting earlier links. [d-blink](https://arxiv.org/abs/1909.06039)
keeps blocking inside a joint model. Here a component cut would lose cross
assignments even at zero background. Global counts also couple births.
No component independence, boundary truncation, or independent cohort
solves are assumed. Full enumeration remains the small input oracle.
A global beam has poor mass certificates at this scale. Mean-field VI
requires a new treatment of correlations. Choose an explicit bounded
global Gibbs backend, retaining joint samples and testable conditionals.

After removing one row, for k remaining blocks and an existing block of
size s the unscaled birth and join weights are:

| Prior | Birth | Join |
| --- | --- | --- |
| DP / PY | θ + kd | s − d |
| M-EP | λn + kd | s − d |
| ESC geometric | (k+1)p | (s+1)(1−p) |
| Kolchin geometric | ρnp | (s+1)(1−p) |

Multiply the join weight by the exponential of the sum of incident
energies to that block. Verify against enumeration. [M-EP](https://arxiv.org/abs/2507.18101)
uses the original n throughout a sweep. Preserve [exchanger](https://github.com/cleanzr/exchanger),
CHOMPER and SALSO as whole-system comparisons. Keep the 100 permutations
of the ordered reference and the conditional three/six-row evidence separate.

Use a separate population pin, no relaxation of the dense 256-row profile.
Bound n at 4096 for this profile, with tighter independent edge, diagnostic,
memory, work and journal byte checks. Preflight before expansion. With m
measurements, q requested pairs, D saved draws and S total sweeps, target
O(n+m+q+nD) storage and O(S(n²+m+q)) work. Dense diagnostics are opt-in
for evaluation. Reject incomplete runs. Report chain disagreement,
occupancy and largest block. Keep order, seed, repeated samples and both
conditional probability tails. Empirical joint mass and conditional
marginals are different Monte Carlo estimates. No missing-mass certificate.
The [convergence review](https://doi.org/10.1146/annurev-statistics-040522-114848)
motivates multiple dispersed starts, sensitivity checks and abstention.
Agreement of monitored summaries cannot prove mixing.

## Evaluation gates

* Reuse actual Splink and multimodal provenance. Index multiple exact keys,
  q-grams and context with posting budgets. Benchmark pre-inference recall,
  missed links, comparisons, degree, reduction, ablations, time and memory.
  [Filtering alternatives](https://github.com/gpapadis/ContinuousFilteringBenchmark)
  include suffixes, meta-blocking and MinHash. [Embedding blocking](https://doi.org/10.1016/j.is.2026.102785)
  needs separately authorized vectors. Preserve spatial, temporal and
  visual routes without inventing features for name-only panels.
* Freeze training on disjoint entities. Match prior pair rates at training
  size. Share one candidate graph, calibration, seed schedule, loss set
  and budget across families per evaluation roster. Score every pair.
  Exercise additions, removals and changed cluster sizes with frozen
  parameters. Never equate prior projectivity and posterior reuse.
* Compare log loss, Brier, [precision–recall](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432),
  calibration, risk–coverage and a training baseline. Bootstrap entities
  jointly. Separately test known inclusion probabilities on sampled whole
  entities following [ER-Evaluation](https://er-evaluation.readthedocs.io/).
  Evaluate bounded MAP, symmetric and asymmetric Binder and VI against
  the same draws. Expose search limits and ties. Score resulting pair and
  entity errors before deferral. No automatic decision on disagreement.

## History, authority and handoff

Version a separate sparse scientific ledger under exclusive ownership.
Authorize the entire scope before reading or extracting anything and keep
revocation serialized through each action. Bind every revision to the
exact model, observations, prior assignments, generation, providers,
evidence, budget, calibration limits and joint samples. Require independently
approved contents on recovery and transfer. A retry either recovers
the same revision or fails. Keep effective intervals and transaction
versions. Reuse an identical solve only on fully unchanged scientific
inputs with fresh authority. Recompute globally on dependent changes.
Reconcile existing identities per world, retaining unresolved observations
and preserving historical splits and merges. No materialization port.

Recheck GOL, SpiceDB, durable PostgreSQL approvals and stale writers.
[Failover](https://www.postgresql.org/docs/current/warm-standby-failover.html)
requires fencing the old primary. Test a controlled handoff separately
from network partitions and arbitrary writers. Only after qualification,
prepare a versioned, one-way consumer contract. No causal feedback or
changes to Amarth. Require independent mathematical and security review
and record exact BuildBuddy revisions before acceptance.
