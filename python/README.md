# licorne Python bindings

`licorne` exposes LI-ESKG V2 without prescribing how observations are
analyzed. Galadril or another upstream system may encode document mentions,
face embeddings, Splink features, audio signatures, spatial measurements, or
proprietary model output in an observation payload. LI-ESKG validates provider
provenance and statistical outputs, builds the collective factor graph, and
commits versioned identity decisions.

The binding provides:

- immutable modality-neutral observations and opaque quality metadata;
- dynamically supplied Python candidate/factor providers;
- validated candidate ADTs, statistically typed contributions, and direct
  Sum-Product inference;
- the bounded hot workspace, atomic storage contracts, authoritative host
  graph, and standards projector;
- bounded Crossbeam ingestion, fair tenant scheduling, a fixed worker set, and
  Tokio-backed `asyncio` results;
- isolated per-tenant ledgers/runtimes sharing only scrubbed allocation pools;
- optional spatial utilities and an H3 index, with no H3 dependency in the
  default resolver semantics.

## Dynamic provider protocol

A provider owns blocking, candidate retrieval, model execution, calibration,
and any persistent index. It receives a complete batch once for candidate
generation and once for factor emission. Returning an integer is shorthand for
`Candidate.latent(id)`; `Candidate.known(...)` references an authoritative host
entity without loading it into the hot workspace.

Callbacks are synchronous because they execute in a bounded native worker.
Async AI pipelines should run in Galadril before submission and place
their canonical analysis in `Observation.payload`. A provider may query a
persistent database or ANN service from its callback, but a native Rust
provider is preferable for very hot numeric loops.

```python
import asyncio
import contextlib
import json
import licorne


class ClientProvider:
    provider_id = 7
    schema_id = 41
    model_version = 12
    calibration_id = 3

    def __init__(self, persistent_index) -> None:
        self.index = persistent_index

    def generate_candidates(self, observations, context):
        # The index can be Splink blocking tables, HNSW, pgvector, a face
        # index, H3, or a client-specific hybrid. It returns stable ledger IDs.
        return [
            self.index.top_k(
                json.loads(observation.payload),
                snapshot=context.candidate_snapshot,
            )
            for observation in observations
        ]

    def emit_factors(self, observations, candidates, context):
        factors = []
        for variable, (observation, domain) in enumerate(
            zip(observations, candidates)
        ):
            scores = self.index.calibrated_log_likelihoods(
                json.loads(observation.payload), domain
            )
            potentials = [*scores, -10.0, -16.0]  # candidate..., new, noise
            contribution = licorne.ScoreContribution(
                max(scores, default=-10.0),
                "log_likelihood_ratio",
                self.provider_id,
                self.model_version,
                self.calibration_id,
                "client-7/entity-resolution-v12",
            )
            factors.append(
                licorne.FactorTable(
                    [variable],
                    [len(potentials)],
                    potentials,
                    contributions=[contribution],
                )
            )
        return factors


async def consume(
    resolver: licorne.AsyncResolver, notifications: asyncio.Queue
) -> None:
    while not resolver.closed:
        await notifications.put(await resolver.next_result())


async def main(index) -> None:
    resolver = licorne.AsyncResolver(
        providers=[ClientProvider(index)],
        tenant_id="client-7",
        candidate_snapshot=index.snapshot_version,
        ledger_root="./data/resolution-ledgers",
    )
    notifications = asyncio.Queue(maxsize=128)
    pump = asyncio.create_task(consume(resolver, notifications))

    analysis = json.dumps({"mentions": [{"name": "Ada"}]}).encode()
    resolver.submit(licorne.Observation(1, 4, 20, 1_000_000, analysis))
    batch = await notifications.get()
    batch.raise_for_error()
    assert batch.tenant_id == "client-7"

    resolver.close()
    pump.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await pump
    await resolver.wait_closed()
```

## Pooled tenant isolation

One resolver owns a bounded round-robin scheduler and fixed execution-thread
set. Each registered tenant still owns a distinct `ResolutionRuntime`, ledger,
provider set, snapshot, and ID sequence. Only `HotWorkspace` and
`WorkerScratch` allocations cross tenants, and a lease is zeroized before it
can return to the idle pool.

```python
resolver = licorne.AsyncResolver(
    tenant_id="client-a",
    providers=[ClientProvider(index_a)],
    ledger_root="./data/tenant-ledgers",
    worker_threads=4,
    pool_max_idle=4,
)
resolver.register_tenant(
    "client-b",
    providers=[ClientProvider(index_b)],
    candidate_snapshot=index_b.snapshot_version,
)

resolver.submit(client_a_observation)
resolver.submit(client_b_observation, tenant_id="client-b")
resolver.flush_all()
```

Tenant identifiers are restricted to safe ASCII path components. With
`ledger_root`, durable ledgers are created only as direct, non-symlink child
directories; arbitrary per-tenant paths are never accepted. `ledger_path`
remains available only for the backward-compatible default single tenant and
cannot be combined with `ledger_root`.

## Large persistent deployments

The hot workspace is a cache, not the identity catalogue or audit history.
For millions of historical identities:

1. Persist observations, inferences, decisions, lifecycle records, and stable
   identity IDs in the resolution ledger. Put large media in object storage.
2. Persist one or more provider-owned retrieval indexes containing compact
   identity summaries and the ledger identity ID they represent.
3. At query time, retrieve only a finite top-k candidate set from the coherent
   index snapshot. Hydrate only those summaries or their local Markov blanket.
4. Commit the selected stable ID. The provider/index consumer then updates its
   summary idempotently from the committed notification.
5. On restart, restore ledger and index checkpoints, their high-water ID marks,
   and snapshot versions, then replay only the post-checkpoint log segment.
   `AsyncResolver(ledger_path=...)` uses the binding's RocksDB durable ledger.

The current reference RocksDB adapter reconstructs its indexes by replaying the
complete ordered log. It is restart-correct, but a multi-million-identity
deployment should add checkpointed/paged indexes behind the same
`ResolutionLedger` contract so only current descriptors and the post-checkpoint
delta are restored. The high-water-mark contract prevents stable ID reuse in
either implementation.

Past raw observations are therefore not required in RAM for ordinary matching.
They are loaded only for audit, correction, split/reassignment, or rebuilding a
provider summary. Exact local inference additionally requires the induced
boundary factor; omitting or truncating it must be recorded as an approximation.

`H3CandidateIndex` is merely one possible provider index. A spatial provider
can parse location analysis from its payload, call `query()`, retrieve indexed
spatial summaries with `get()`, and emit calibrated spatial factors. Documents
and images need never instantiate H3.

## Development

```console
python -m venv .venv
. .venv/bin/activate
pip install maturin pytest
maturin develop --manifest-path python/Cargo.toml
pytest python/tests
```

## Experimental local sealed scheduling

`LocalLane(tenant, scope, generation, capacity, solve)` is an opt-in,
single-owner in-memory fixture for testing a trusted joint callback.
Use one dedicated lane per private generation. A lane has one worker
and 1–64 slots. The owner bounds lane count, provider memory and work.
The fixed workspace is `private` and the collection is `observations`.
The caller supplies stable tenant, scope and generation pins and ensures
that each occurrence revision resolves to a unique approved payload.
The lane has no ledger, host writes, independent authorization service,
shared durable paths or advertised LI/2 deployment capability.

Build 1–256 handles with `lane.occurrence(installation, key, revision)`.
Use `lane.submit_batch(sequence, rows)` once per ordered batch. The private
positive u64 sequence strictly increases on successful admission. The
worker calls `solve(rows)` once, with the entire ordered list. Return a
list of (zero-based position, identity marginal) pairs covering exactly
that list. The runtime validates finite probabilities and restores caller
order. A callback failure rejects the entire result. No automatic retry.

Retain the returned operation for `status(op)`, `cancel(op)` and
`await_result(op, timeout_ms)`. The last call waits synchronously with
the interpreter released. Timeout preserves the operation. Successful
consumption or a settled failure frees the slot. Explicit cancellation
suppresses unread output and retains capacity through settlement and
consumption. Losing the operation leaves that slot occupied until close.
Always call `close()` in a finally block after waiters return. This cancels
outstanding work and joins the worker. Providers must terminate and avoid
owning or calling into their lane. An uncooperative provider can block
shutdown and needs external confinement. No timing isolation is claimed.

### Private joint inference

`LocalCollective` is an opt-in, single-owner in-memory resolver. Its native
worker admits one joint energy, enumerates canonical birth partitions with
noise and returns co-reference probabilities with the first submitted row.
The first value is the probability that row is not noise. No Python callback
runs on the worker.

```python
from licorne import LocalCollective, LocalEvidence

rows = tuple(
    LocalEvidence("tenant", "owner", "g1", source, "7", "r1", source)
    for source in ("a", "b")
)
lane = LocalCollective(rows, "model-1", (0.0,) * 6, 1)
try:
    operation = lane.submit_batch(1, rows)
    probabilities = lane.await_result(
        operation, 3000
    )  # approximately [0.6, 0.2]
finally:
    lane.close()
```

The owner authenticates and freezes the entire manifest, including scope,
tenant, generation, origins, complete selection and calibrated log weights.
Each original record needs a distinct installation/key and independent
origin. Transforms, existing identities and incomplete gates are unsupported.
Use one to six rows. Tensor axes are sorted by canonical observation reference
(installation then key for this profile), irrespective of submission order.
Axis i, counting from zero, has birth labels 0 through i, followed by noise.
Supply a tuple of finite floats in row-major order, last axis fastest,
with shape (2, 3, ..., n + 1). Invalid partitions have zero support.
Results follow the exact pinned submission order.

Each instance uses one worker, 1 to 64 combined queued, running and unread
slots and at most 1024 accepted evidence markers. Operation keys are positive,
strictly increasing u64 values. A timeout preserves the slot for retry.
Cancellation suppresses unread output and retains capacity until the worker
settles and the caller consumes the cancellation. Invalidation permanently
denies access. Delivery linearizes when the native vector is removed under
the live gate. Python list construction can complete after invalidation.
Close invalidates before joining, and waits and joins release the interpreter.
An ongoing native solve polls authority and pending items drain through
denial. No worker requires Python or external I/O. Call close explicitly.

This fixture supplies no durable replay, correction, identity allocation,
host effects or multi-principal permission checks. Each instance has its own
lifecycle and handles. The host must retire obsolete instances explicitly.
