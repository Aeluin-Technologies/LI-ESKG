# LI-ESKG

[Paper](papers/paper.pdf) | [GitHub](https://github.com/Aeluin-Technologies/LI-ESKG)

LI-ESKG integrates uncertain entity resolution with an authoritative
event-state knowledge graph. The implementation separates three planes:

- an active, allocation-reusing probabilistic workspace;
- an append-only resolution ledger containing immutable evidence, inference,
  decisions, revisions, dependencies, outbox entries, and receipts;
- a host-only graph containing accepted native event-state relations.

## Identity hypotheses

The private [generative v2 profile](docs/general/Implementation.md) models
dependent trajectories, shared measurement errors and missingness under
explicit partition priors. The [qualification report](docs/general/Results.md)
retains failed calibration, recall and diagnostic gates. All decisions
abstain. See the [replacement index](docs/consolidation/README.md) for the
history and scope of the three draft deliveries.

The [generative evidence study](docs/latent/Results.md) evaluates source
distortion, five sampling methods, variational inference, blocking and
abstention. See the [mathematical assumptions](docs/latent/Design.md)
before comparing results. This research path cannot publish identities.

The experimental [global population route](docs/v3/Population.md) keeps
all occurrences in a single question. Read the [qualification report](docs/v3/Qualification.md)
before using the measured probabilities and the [handoff contract](docs/v3/Consumer.md)
before preparing any one-way scientific integration. No default family or
automatic materialization is enabled.

The [operating guide](docs/v2/Identity-Resolution.md) covers the optional
Splink 5 bridge, multimodal candidate union, competing partitions, private
history, review and delivery. See the [reproducible BuildBuddy results](docs/v2/Identity-Qualification.md)
for direct recall, full-panel inference, abstention and the limits of
the authority checks. The [technology matrix](docs/v2/research/LI-Identity-Decisions.md)
explains the solver choices. These studies have separate workloads from
the historical microbenchmarks below.

## Python

The typed `licorne` extension exposes V2 observations, collective inference,
dynamic client-defined candidate/factor providers, the hot workspace and
storage contracts, host-graph materialization, standards projection, and a
bounded asynchronous resolver. Its pooled single-tenant scheduler keeps one
ledger and logical runtime per tenant while sharing only scrubbed workspace
allocations and a fixed execution-thread set. H3 is available only as an
optional provider index; it has no role in default resolution semantics.

See the [Python guide](python/README.md) for installation and an asynchronous
create-then-match example.

## Benchmarks

Benchmarked on a M2 Apple chip.

| Benchmark | Scale | Execution Time | Throughput |
| :--- | :--- | :--- | :--- |
| **Observation Partition** | 500,000 obs | 69.8 ms | 7.16 Melem/s |
| **Identity Uniqueness** | 400,000 nodes | 2.30 ms | 173.77 Melem/s |
| **Causal Acyclicity** | 300,000 rels | 3.95 ms | 76.05 Melem/s |
| **Batch Insertion** | 1,000,000 items | 76.4 µs | 13.09 Gelem/s |
| **Active Belief Query** | 1,000,000 items | 4.37 ms | 228.78 Melem/s |
| **Runtime Pipeline** | 10,000x10 | 167 ms | 598.8 Kelem/s |
