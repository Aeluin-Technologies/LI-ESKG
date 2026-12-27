"""Authorized full-profile resolution through the native LI journal.

The trusted host supplies an exclusive, rollback-protected database and
authenticates the complete plan including each measurement's original roots.
The lease serializes revocation with every callback and the return. It must
refuse derived identity inputs and any missing, stale or disallowed fields
before the extractor runs. Never advertise lease support on a check-only API.
"""

import json
import sqlite3
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Literal, Protocol

import licorne

from .adapter import project
from .contracts import FuzzyCalibration, Record, Reference, Refused, Scope
from .fuzzy import predict_batch
from .union import predict_union


@dataclass(frozen=True, slots=True, repr=False)
class Definition:
    """Host-authenticated deployment of li.identity@1.0.0.ProposalEnvelope."""

    source: str
    generation: str
    deployment: str
    archive: str
    compiled: str
    verification: str


type Keys = tuple[tuple[int, ...], ...]
type Positions = tuple[tuple[tuple[float, float] | None, ...], float]
type Times = tuple[tuple[int | None, ...], int]
type Visual = tuple[tuple[tuple[float, ...] | None, ...], float]
type Features = tuple[Keys | Positions | Times | Visual, ...]


@dataclass(frozen=True, slots=True, repr=False)
class Strategy:
    """Host-approved, row-aligned modality. Payloads arrive under lease."""

    kind: Literal[
        "Document",
        "Contextual",
        "Spatial",
        "SpatialCells",
        "Temporal",
        "Visual",
    ]
    provider: int
    schema: int
    model_version: int
    calibration_id: int


@dataclass(frozen=True, slots=True)
class PartitionSpec:
    """Explicit experimental prior, in millionths. None means unresolved.

    The native registry validates all fields before extraction. A missing
    Plan.partition is reserved for the historical block law.
    """

    family: (
        Literal["ep-v1", "mep-v1", "esc-geometric-v1", "kolchin-geometric-v1"]
        | None
    ) = None
    profile: Literal[
        "standard_entity_resolution",
        "general_clustering",
        "multi_file_linkage",
        "longitudinal_identity",
        "custom_partition_model",
    ] = "standard_entity_resolution"
    theta_ppm: int | None = None
    lambda_ppm: int | None = None
    discount_ppm: int | None = None
    rate_ppm: int | None = None
    success_ppm: int | None = None

    def wire(self) -> dict[str, object]:
        """Do not supply undeclared defaults for missing hyperparameters."""
        prior: dict[str, object] = {"family": self.family}
        for name, value in (
            ("theta_ppm", self.theta_ppm),
            ("lambda_ppm", self.lambda_ppm),
            ("discount_ppm", self.discount_ppm),
            ("rate_ppm", self.rate_ppm),
            ("success_ppm", self.success_ppm),
        ):
            if value is not None:
                prior[name] = value
        return {"profile": self.profile, "prior": prior}


@dataclass(frozen=True, slots=True, repr=False)
class Plan:
    """Single scoped request. References must be in increasing ID order."""

    tenant: str
    issuer: tuple[str, str, str, str]
    view: str
    epoch: str
    scope: Scope
    definition: Definition
    operation: str
    question: str
    valid: tuple[int, int]
    roster: tuple[Reference, ...]
    model: FuzzyCalibration
    refutation: str
    previous: str | None = None
    must_link: tuple[tuple[int, int], ...] = ()
    cannot_link: tuple[tuple[int, int], ...] = ()
    accepted: tuple[int, ...] | None = None
    contest: bool = False
    beam: int | None = None
    block_weight: float = 0.0
    strategies: tuple[Strategy, ...] = ()
    pool: Literal["pooled-llr/v1", "roster-llr/v2"] = "pooled-llr/v1"
    partition: PartitionSpec | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Session:
    """Check all four rights at their respective native boundaries.

    The host must authorize the closed history on recover/history, all
    dependencies for extract/publish/transfer, and the complete replacement
    at materialize. The replacement key includes tenant, view and operation.
    For resume, supply the exact UTF-8 bytes approved at publish, selected
    independently of the journal under this operation's current lease.
    """

    check: Callable[[str, str], bool]
    active: Callable[[Scope], bool]
    replace: Callable[[str, str], bool]
    features: Callable[[], Features] = tuple
    publication: bytes | None = None


class Authority(Protocol):
    """Authenticate original roots, model, purpose and decision authority."""

    def hold(self, plan: Plan) -> AbstractContextManager[Session]: ...


@dataclass(frozen=True, slots=True, repr=False)
class Result:
    """Private scientific exchange. No external publication is implied."""

    revision: int
    replayed: bool
    exchange: str
    decision: str
    partitions: list[tuple[list[int], float]]
    marginals: list[tuple[int, int, float]]


def _wire(plan: Plan) -> str:
    model = plan.model
    train = model.training
    params = (
        "splink-5.0.0/duckdb-2.0.0",
        "li-splink/jw88-postcode/union/v2"
        if plan.strategies
        else "li-splink/jw88-postcode/full/v2",
        plan.scope.host_snapshot,
        plan.scope.candidate_snapshot,
        plan.must_link,
        plan.cannot_link,
        plan.beam,
        plan.block_weight,
        model.prior,
        model.name.m,
        model.name.u,
        model.name_near.m,
        model.name_near.u,
        model.postcode.m,
        model.postcode.u,
        model.name_frequency_adjustment,
        model.population,
        (
            train.scope.pin.hex(),
            train.scope.candidate_snapshot,
            train.scope.host_snapshot,
            train.sha256.hex(),
            train.observations,
        )
        if train
        else None,
    )
    # Preserve the historical request and model digest byte for byte.
    legacy = plan.pool == "pooled-llr/v1"
    pool_fields: dict[str, str] = {} if legacy else {"pool": plan.pool}
    model_params = params if legacy else (*params, plan.pool)
    params_digest = sha256(
        json.dumps(model_params, allow_nan=False).encode()
    ).hexdigest()
    roster = [(r.id, r.source, r.content_hash.hex()) for r in plan.roster]
    return json.dumps(
        {
            "tenant": plan.tenant,
            "issuer": plan.issuer,
            "view": plan.view,
            "epoch": plan.epoch,
            "scope": plan.scope.pin.hex(),
            "definition": asdict(plan.definition),
            "operation": plan.operation,
            "question": plan.question,
            "previous": plan.previous,
            "valid": plan.valid,
            "roster": roster,
            "strategies": [asdict(s) for s in plan.strategies],
            "provider": model.provider_id,
            "model_version": model.model_version,
            "calibration_id": model.calibration_id,
            "model": params_digest,
            "population": model.population,
            "training": train.sha256.hex() if train else None,
            "refutation": plan.refutation,
            "must_link": plan.must_link,
            "cannot_link": plan.cannot_link,
            "accepted": plan.accepted,
            "contest": plan.contest,
            "beam": plan.beam,
            "block_weight": plan.block_weight,
            **pool_fields,
            **(
                {"partition": plan.partition.wire()}
                if plan.partition is not None
                else {}
            ),
        },
        allow_nan=False,
    )


@dataclass(slots=True, repr=False)
class _Host:
    db: sqlite3.Connection
    session: Session
    plan: Plan
    extract: Callable[[Plan], tuple[Record, ...]]

    rows: tuple[Record, ...] = ()

    def approved_publication(self) -> bytes | None:
        """Provide the immutable host decision without reading SQLite."""
        return self.session.publication

    def features(self) -> str:
        if not self.plan.strategies:
            return "[]"
        data = self.session.features()
        wire = json.dumps(
            [
                {s.kind: values}
                for s, values in zip(self.plan.strategies, data, strict=True)
            ],
            allow_nan=False,
            separators=(",", ":"),
        )
        if len(wire) > 4 << 20 or not self.check(
            "extract", sha256(wire.encode()).hexdigest()
        ):
            raise Refused("features")
        return wire

    def rescore(
        self, pairs: list[tuple[int, int]]
    ) -> list[tuple[int, int, str, float, float]]:
        p = self.plan
        evidence = predict_union(
            p.scope, self.rows, p.model, self.session.active, tuple(pairs)
        )
        if evidence.inputs != p.roster or evidence.incoming_ids:
            raise Refused("projection")
        idx = {r: i for i, r in enumerate(p.roster)}
        return [
            (
                idx[pair.left],
                idx[pair.right],
                pair.rule,
                pair.probability,
                pair.weight,
            )
            for pair in evidence.pairs
        ]

    def check(self, phase: str, payload: str) -> bool:
        training = self.plan.model.training
        return (
            self.session.check(phase, payload) is True
            and self.session.active(self.plan.scope) is True
            and (
                training is None or self.session.active(training.scope) is True
            )
        )

    def get(self, key: bytes) -> bytes | None:
        row = self.db.execute(
            "SELECT v FROM li_proposals WHERE k = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        value: object = row[0]
        if not isinstance(value, bytes):
            raise Refused("storage")
        return value

    def has_key_in_range(self, first: bytes, end: bytes) -> bool:
        """Probe one scoped primary-key interval without reading payloads."""
        row = self.db.execute(
            "SELECT 1 FROM li_proposals WHERE k >= ? AND k < ? LIMIT 1",
            (first, end),
        ).fetchone()
        return row is not None

    def write(self, records: list[tuple[bytes, bytes]]) -> None:
        if self.db.in_transaction:
            raise Refused("transaction")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.executemany(
                "INSERT INTO li_proposals(k,v) VALUES (?,?) "
                "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                records,
            )
            self.db.execute("COMMIT")
        except BaseException:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise

    def predict(
        self,
    ) -> tuple[float, bytes, list[tuple[int, int, str, float, float]]]:
        p = self.plan
        records = self.extract(p)
        if type(records) is not tuple or len(records) != len(p.roster):
            raise Refused("roster")
        # Snapshot mutable getters once and refuse a different approved roster
        # before any field enters a frequency table.
        frozen: list[Record] = []
        for record, ref in zip(records, p.roster, strict=True):
            obs = record.observation
            if Reference(obs.id, obs.source, obs.content_hash) != ref:
                raise Refused("roster")
            frozen.append(Record(ref, record.name, record.postcode))
        self.rows = tuple(frozen)
        _, _, digest = project(self.rows)
        if not self.check("extract", digest.hex()):
            raise Refused("projection")
        evidence = predict_batch(
            p.scope, tuple(frozen), p.model, self.session.active
        )
        if (
            evidence.inputs != p.roster
            or evidence.incoming_ids
            or digest != evidence.projection_sha256
        ):
            raise Refused("projection")
        idx = {r: i for i, r in enumerate(p.roster)}
        return (
            p.model.prior,
            digest,
            [
                (
                    idx[pair.left],
                    idx[pair.right],
                    pair.rule,
                    pair.probability,
                    pair.weight,
                )
                for pair in evidence.pairs
            ],
        )

    def replace(self, operation: str, timeline: str) -> bool:
        return self.session.replace(operation, timeline) is True


def _run(
    db: sqlite3.Connection,
    authority: Authority,
    plan: Plan,
    extract: Callable[[Plan], tuple[Record, ...]],
    *,
    deliver: bool,
    replay: bool,
) -> Result:
    """Resolve one authenticated cohort. Failures after commit require replay.

    The lease must cover this database's exclusive writer and idempotent
    destination. Never expose a bare database path to untrusted callers.
    Reuse an operation only for a byte-equivalent frozen plan and projection.
    """
    try:
        # A custom row factory may translate an existing row into None,
        # hiding an event or its head during recovery.
        if db.row_factory is not None or db.in_transaction:
            raise Refused("storage")
        if not 1 <= len(plan.roster) <= 256:
            raise Refused("admission")
        with authority.hold(plan) as lease:
            host = _Host(db, lease, plan, extract)
            if not host.check("recover", ""):
                raise Refused("admission")
            db.execute(
                "CREATE TABLE IF NOT EXISTS li_proposals "
                "(k BLOB PRIMARY KEY NOT NULL, v BLOB NOT NULL) WITHOUT ROWID"
            )
            return Result(
                *licorne.resolve_identity(_wire(plan), host, deliver, replay)
            )
    except Exception:
        pass
    raise Refused("resolution")


def resolve(
    db: sqlite3.Connection,
    authority: Authority,
    plan: Plan,
    extract: Callable[[Plan], tuple[Record, ...]],
    *,
    deliver: bool = False,
) -> Result:
    """Resolve and journal under exclusive authority. Delivery is opt-in."""
    return _run(db, authority, plan, extract, deliver=deliver, replay=False)


def resume(
    db: sqlite3.Connection,
    authority: Authority,
    plan: Plan,
    *,
    deliver: bool = False,
) -> Result:
    """Reauthorize the exact historical plan without opening the provider."""

    def unavailable(_: Plan) -> tuple[Record, ...]:
        raise Refused("provider")

    return _run(db, authority, plan, unavailable, deliver=deliver, replay=True)
