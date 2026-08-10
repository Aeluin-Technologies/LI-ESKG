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
- a bounded Crossbeam ingestion queue and Tokio-backed `asyncio` results;
- optional spatial utilities and an H3 index, with no H3 dependency in the
  default resolver semantics.

## Dynamic provider protocol

A provider owns blocking, candidate retrieval, model execution, calibration,
and any persistent index. It receives a complete batch once for candidate
generation and once for factor emission. Returning an integer is shorthand for
`Candidate.latent(id)`; `Candidate.known(...)` references an authoritative host
entity without loading it into the hot workspace.

Callbacks are synchronous because they execute in the dedicated resolver
worker. Async AI pipelines should run in Galadril before submission and place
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
        candidate_snapshot=index.snapshot_version,
        ledger_path="./data/client-7-resolution-ledger",
    )
    notifications = asyncio.Queue(maxsize=128)
    pump = asyncio.create_task(consume(resolver, notifications))

    analysis = json.dumps({"mentions": [{"name": "Ada"}]}).encode()
    resolver.submit(licorne.Observation(1, 4, 20, 1_000_000, analysis))
    batch = await notifications.get()
    batch.raise_for_error()

    resolver.close()
    pump.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await pump
    await resolver.wait_closed()
```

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
