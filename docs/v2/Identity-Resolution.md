# Operating the LI identity proposal profile

[Partition registry](Partition-Registry.md) · [Partition model selection](Identity-Selection.md) · [Scientific results](Identity-Qualification.md) · [Technology decisions](research/LI-Identity-Decisions.md) · [Source profiles](../../providers/splink/PROFILES.md)

This guide describes the implemented interfaces. The architecture and
roadmap documents also discuss designs beyond these interfaces. Keep the
existing durable runtime for known-reference decisions, latent ID allocation,
lifecycle transitions and host assertions. Use the private proposal path
to compare alternative partitions of a **closed** roster of occurrences.
The host owns the mapping from reviewed blocks to durable graph identities.

## Choose a computation

| Question | Entry point | Result and boundary |
| --- | --- | --- |
| Assignment marginals with existing identities, New and Noise | [SumProductSolver](../../crates/li-inference/src/solver.rs) | Exact on a supplied forest. A cycle reports convergence or iteration limit. No implicit joint posterior. |
| Known references, birth alternatives, typed relation states and outside support | [finite](../../crates/li-inference/src/finite.rs) | Bounded exhaustive worlds, draws and component refresh. Reuse requires compatible authenticated cuts. |
| Competing latent partitions under hard and soft constraints | [partitions](../../crates/li-inference/src/partitions.rs) | Exact or beam search. Sparse pair energies, must-link, cannot-link and ordered equality patterns on 2–16 axes. Up to 256 occurrences subject to work and capacity. |
| Structured scoring and reviewed private proposals | [resolve_union](../../crates/li-runtime/src/identity.rs) or [Python bridge](../../providers/splink/src/li_splink/bridge.py) | Admitted Splink projection, native candidate union, joint energy, revision and outbox. The Python profile exposes pair constraints. Rust also accepts n-ary patterns. |
| Full, unconstrained panel with a fixed record order | [ordered::Law](../../crates/li-inference/src/ordered.rs) | Compact distribution for up to 512 rows, exact marginals and log probability for any canonical partition. Explicit conditional model, no journal or delivery authority. |

## Run a private question

The [integration fixture](../../providers/splink/integration/test_bridge.py)
shows the complete typed construction. Its test authority must stay in
tests. A trusted host supplies the database, plan, extraction callback,
destination and revocation fence.

```python
from li_splink.bridge import resolve, resume

result = resolve(db, authority, plan, extract, deliver=False)
# After a restart, reopen the same private database under a fresh lease.
recovered = resume(reopened_db, authority, plan, deliver=False)
```

1. Bind tenant, issuer, view, purpose, policy epoch, GOL definition,
   question, operation, valid interval in UTC microseconds, ordered
   observation revisions, training and measurement roots, selection
   rules, model and calibration versions. Use a new operation and name the
   previous head for a correction. Specify which further observation could
   disprove the hypothesis. The authenticated plan is the unit of replay.
2. Hold exclusive access through return. Authorize the complete historical
   view before storage access. Authorize **read**, **contribute** and
   **influence** before extraction, including absent candidates, features,
   ordering, TF and training populations. Reject partial manifests, stale
   generations and evidence descended from the answer. The host must bind
   independently attested original roots. A caller-supplied digest or an
   empty declared parent list cannot establish independence.
3. Return only normalized authorized records in increasing ID order.
   Declare one unique provider ID per strategy. Return aligned feature
   arrays in declaration order from the leased session. Keep all data
   private, including results, counts, selectors and diagnostic timing.
   Each request uses a fresh in-memory DuckDB. No cross-tenant TF or
   predictive cache exists in the adapter.
4. Splink produces unthresholded pairs. LI collects all modalities and
   preserves each direct selector. On additional edges, Splink re-scores
   the complete union with the same full reference table. LI rejects
   deviations from the first predictions, missing pairs, repeated pairs
   or invalid provenance. Only the replacement set enters the factor.
5. The solver proposes a distribution. For exact rosters of two to six
   records, [review](../../crates/li-inference/src/partitions/review.rs)
   compares expected loss with abstention and reports ties. A tie always
   defers the recommendation. Check `exchange` for the status,
   basis, support and omitted mass bound. For a reviewed revision authorize
   the full canonical assignment under a **new** operation. Only an exact
   supported partition can be accepted. A contest and an abstention stay
   distinct from an unreconciled accepted revision. A single high edge
   weight never creates a host entity.
6. Recheck publication and transfer rights. Preserve the exact approved
   proposal bytes outside the journal. Under a new lease supply them via
   Session.publication for resume. The [PostgreSQL host](../../providers/postgres/README.md)
   provides this record and a fenced destination on one primary. For a pending replacement or
   withdrawal request `deliver=True` with independent materialization
   authority. The sink must replace the entire effective timeline
   atomically and idempotently by scoped operation. Avoid delegating an
   unfinished write beyond the fence. On uncertain outcome reopen and
   resume the identical operation. A failed transfer can follow a durable
   commit. Replay rechecks the plan and rights without rerunning Splink.

The Python profile limits the plan to 256 KiB, supplemental feature JSON
to 4 MiB and encoded host transfers to 16 MiB. Search charges up to four
million units. An exact request can truncate far below the row limit.
The optional beam uses tolerance 1e-6. Neither a timeout nor a truncated
law may be silently substituted for an accepted partition.

## Evidence and meaning

[CandidateProvider](../../crates/li-factors/src/candidates.rs) and
[Signal](../../crates/li-factors/src/candidates/signals.rs) separate
admission, retrieval and probability. A provider declares its modality,
version, contribution, admission assumptions and scientific restriction.
The approved artifact pins schema, model and calibration. The generation
binds every producer to the ordered roster and authority.

| Channel | Supported measurement | Interpretation |
| --- | --- | --- |
| Structured | Exact and Jaro-Winkler name levels, postcode, native Splink passes | One conditional comparison model. Other identifiers require a declared profile. |
| Spatial | Great-circle radius or pre-approved cells such as H3 neighborhoods | Proximity or cell overlap. Cell boundaries and location error matter. |
| Temporal | Aligned timestamps and a window | A retrieval opportunity. Persistent identity needs a temporal model. |
| Visual | Finite nonzero descriptors under a common approved encoder | Cosine threshold only. No embedding generation or image transfer is needed. |
| Document | Scoped reference IDs, including mention or fragment keys | Shared reference. Repeated mentions need independent evidence to add weight. |
| Contextual | Scoped roles, relationships, events or history references | Shared context can have many occupants. Reject feedback from a derived answer. |

The additional channels in the bridge expand support. Their similarities
do not each supply a likelihood. Use a separately admitted joint factor
for calibrated cross-modal interactions. For event-time patterns the Rust
solver accepts an ordered set of axes, local equivalence labels and a
finite energy or exclusion. For example, 010 means the first and last
occurrences coincide with an intervening different identity. Label numbers
are local to each world.

The historical default uses pooled-llr/v1. For m scored pairs, with base-two posterior log odds w and approved random
pair prior r, set e = (ln(2) w − logit(r)) / max(1,m). The private law is

    log q(π) = b number_of_blocks(π) + Σ_same e + Σ_pattern energy − log Z

on feasible canonical partitions for the historical block law. A registered
family replaces the b term with its log prior weight. The pool divisor,
scored support, constraints and publication rights remain independent of
that choice. Every invalid world has zero mass.
Removing log prior odds avoids charging the Splink prior again. Averaging
is a geometric pool of comparisons sharing rows and frequency estimates.
It is a conservative modeling choice, with sensitivity to graph density.
It does not establish a generative likelihood or population calibration.
The opt-in roster-llr/v2 uses max(1,n(n−1)/2) in place of max(1,m).
An exactly neutral new score has no effect on existing weights for a fixed
authorized roster and fixed frequency model. Changing the roster changes
the scale. Reauthorize the model and operation and calibrate separately.
Missing edges are neutral in this law. Marginal co-reference sums over
all supported worlds in which the two labels agree. Approximate
probabilities condition on the retained support. Inspect the missing mass
bound separately. The application abstains on an unqualified approximation,
truncation or exhausted support. A converged approximation remains a proposal.

## Revision and consumption

The [proposal journal](../../crates/li-storage/src/ledger/proposals.rs) stores
the resolution question, observations, candidate graph, competing partitions,
constraints and assumptions, population, provider and calibration pins,
evidence roots, uncertainty, dependencies and refutation conditions. The
request digest commits to the complete constraints. Preserve the underlying
authorized plan and model artifacts to reproduce them. An accepted partition
and the host's acknowledged materialization are separate facts.

* Query `as_of(question, valid_at, known_at)` to reconstruct what was known
  about a past event. `operation` selects an immutable revision. A new review
  can merge or split prior blocks over a half-open interval. Old slices
  and their original justification remain accessible under history rights.
* Query `affected(changed_pin, valid_at)` for current questions to revisit.
  Include the original selection or population pin for late arrivals,
  even where no edge existed. Re-run only affected questions. For the finite
  solver use `refresh` on complete manifests. Changes in a global dependency
  can invalidate every component. Splink's incremental path generates
  arriving-to-arriving and prior-to-arriving scores. Refresh older pairs
  if their frequency model changes. Never concatenate stale TF scores.
* Inspect `pending` after restart and use `reconcile` for the current
  replacement. SQLite and the Rust storage backend require one trusted
  owner and rollback protection. The tests cover interrupted operations,
  reopening RocksDB and SQLite, duplicate submission and lost acknowledgments.
  Crash safety of a distributed writer or a machine losing power is outside
  this evidence.

Use `export` with the authorized cut and a synchronous consumer. The
one-way profile `li/identity-proposal/v1` carries a revision and proposal.
The [GOL contract](../../qualification/gol/contract.json) fixes the result
kind to `IdentityHypothesis`. Its [restricted envelope](../../qualification/gol/identity.golt)
carries hex-encoded postcard bytes and BLAKE3, checked against an authenticated
cut. The original inline fixture admits at most 32,600 bytes before hex encoding.
For larger proposals the separate li/identity-blocks/v1 profile authorizes
the ordered manifest, verifies every 16 KiB block and rechecks the full
exchange before release. It retains the original resource limits.
The bridge's private JSON view needs a trusted adapter for this envelope.
The host must reject unsupported definitions and unverified substitutions.
Consumers, including a future Amarth reader, have no return path into LI
evidence. ESKG retains authority over the actual graph.

See [Cedar and GOL](../../qualification/gol/README.md) and
[SpiceDB](../../qualification/spicedb/README.md) for the exact rights,
pins and scope of the real-engine checks. The two independent fixtures
do not establish a deployed common authority. The host must serialize
revocation with reads and effects. A last-minute consistency check alone
cannot provide that guarantee.
