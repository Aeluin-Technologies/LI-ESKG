"""Single-primary PostgreSQL host for the LI bridge.

All policy writers and all publication clients must cooperate. Each lease
owns one fresh autocommit connection until it closes. No transaction pool.
"""

import json
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from hashlib import sha256

from li_splink import Refused
from li_splink.bridge import Plan, Session, _wire
from psycopg import Connection
from psycopg.pq import TransactionStatus

type Database = Connection[tuple[object, ...]]
type Policy = Callable[[Plan, bytes | None], AbstractContextManager[Session]]


@dataclass(frozen=True, slots=True)
class Fence:
    """A ticket is valid on exactly one open backend while the gate is enabled."""

    ticket: int
    backend: int

    @classmethod
    def acquire(cls, db: Database) -> "Fence":
        if not db.autocommit or db.info.transaction_status != TransactionStatus.IDLE:
            raise Refused("autocommit required")
        db.execute("SET statement_timeout = '15s'")
        db.execute("SELECT pg_advisory_lock(71017513)")
        row = db.execute(
            "UPDATE li_gate SET ticket=ticket+1 WHERE enabled RETURNING ticket,pg_backend_pid()"
        ).fetchone()
        if row is None or not isinstance(row[0], int) or not isinstance(row[1], int):
            raise Refused("policy unavailable")
        return cls(row[0], row[1])

    def validate(self, db: Database) -> None:
        row = db.execute(
            "SELECT ticket,pg_backend_pid() FROM li_gate WHERE enabled FOR UPDATE"
        ).fetchone()
        if row != (self.ticket, self.backend):
            raise Refused("expired lease")


def revoke(db: Database, change: Callable[[], None]) -> None:
    """Commit a durable stop before mutation. The callback must raise on uncertainty."""
    fence = Fence.acquire(db)
    if (
        db.execute(
            "UPDATE li_gate SET enabled=false WHERE enabled AND ticket=%s",
            (fence.ticket,),
        ).rowcount
        != 1
    ):
        raise Refused("policy unavailable")
    change()
    if (
        db.execute(
            "UPDATE li_gate SET enabled=true WHERE NOT enabled AND ticket=%s",
            (fence.ticket,),
        ).rowcount
        != 1
    ):
        raise Refused("policy unavailable")


@dataclass(frozen=True, slots=True)
class _Request:
    scope: bytes
    operation: str
    digest: bytes

    @classmethod
    def bind(cls, plan: Plan, purpose: str) -> "_Request":
        if not purpose:
            raise Refused("purpose")
        key = (
            "li/identity-proposal/v1",
            plan.tenant,
            plan.issuer,
            plan.view,
            purpose,
            plan.question,
        )
        return cls(
            sha256(json.dumps(key).encode()).digest(),
            plan.operation,
            sha256(_wire(plan).encode()).digest(),
        )

    def approval(self, db: Database) -> bytes | None:
        row = db.execute(
            "SELECT request,proposal FROM li_approval WHERE scope=%s AND operation=%s",
            (self.scope, self.operation),
        ).fetchone()
        if row is None:
            return None
        if row[0] != self.digest or not isinstance(row[1], bytes):
            raise Refused("conflicting approval")
        return row[1]

    def approve(self, db: Database, fence: Fence, proposal: bytes) -> None:
        with db.transaction():
            fence.validate(db)
            db.execute(
                "INSERT INTO li_approval(scope,operation,request,proposal,generation) "
                "VALUES (%s,%s,%s,%s,%s) ON CONFLICT(scope,operation) DO NOTHING",
                (self.scope, self.operation, self.digest, proposal, fence.ticket),
            )
            if self.approval(db) != proposal:
                raise Refused("conflicting approval")

    def publish(
        self, db: Database, fence: Fence, reviewed: bytes, timeline: bytes
    ) -> None:
        with db.transaction():
            fence.validate(db)
            prior = self.approval(db)
            if prior is None or reviewed != b"[" + prior + b"," + timeline + b"]":
                raise Refused("unauthorized timeline")
            row = db.execute(
                "SELECT operation,generation FROM li_approval WHERE scope=%s "
                "ORDER BY generation DESC LIMIT 1",
                (self.scope,),
            ).fetchone()
            if row is None or row[0] != self.operation or not isinstance(row[1], int):
                raise Refused("superseded")
            key = (self.scope, self.operation)
            db.execute(
                "INSERT INTO li_effect(scope,operation,payload) VALUES (%s,%s,%s) "
                "ON CONFLICT DO NOTHING",
                (*key, timeline),
            )
            if db.execute(
                "SELECT payload FROM li_effect WHERE scope=%s AND operation=%s", key
            ).fetchone() != (timeline,):
                raise Refused("conflicting replacement")
            if db.execute(
                "INSERT INTO li_visible(scope,operation,generation,payload) VALUES (%s,%s,%s,%s) "
                "ON CONFLICT(scope) DO UPDATE SET operation=excluded.operation, "
                "generation=excluded.generation,payload=excluded.payload "
                "WHERE li_visible.generation < excluded.generation",
                (*key, row[1], timeline),
            ).rowcount == 0 and db.execute(
                "SELECT operation,generation,payload FROM li_visible WHERE scope=%s",
                (self.scope,),
            ).fetchone() != (self.operation, row[1], timeline):
                raise Refused("stale replacement")


@dataclass(frozen=True, slots=True)
class Publisher:
    """Authenticate plan and recovery rights before loading private host state."""

    connect: Callable[[], Database]
    purpose: str
    authorize: Callable[[Plan], bool]
    policy: Policy

    @contextmanager
    def hold(self, plan: Plan) -> Iterator[Session]:
        with self.connect() as db:
            fence = Fence.acquire(db)
            if self.authorize(plan) is not True:
                raise Refused("unauthorized")
            request = _Request.bind(plan, self.purpose)
            prior = request.approval(db)
            with self.policy(plan, prior) as host:
                reviewed: bytes | None = None

                def check(phase: str, payload: str) -> bool:
                    nonlocal reviewed
                    reviewed = None
                    fence.validate(db)
                    if host.check(phase, payload) is not True:
                        return False
                    if phase == "publish":
                        training = plan.model.training
                        if host.active(plan.scope) is not True or (
                            training and host.active(training.scope) is not True
                        ):
                            return False
                        request.approve(db, fence, payload.encode())
                    if phase == "materialize":
                        reviewed = payload.encode()
                    fence.validate(db)
                    return True

                def apply(operation: str, timeline: str) -> bool:
                    nonlocal reviewed
                    authorization, reviewed = reviewed, None
                    if operation != plan.operation or authorization is None:
                        return False
                    request.publish(db, fence, authorization, timeline.encode())
                    return True

                yield Session(check, host.active, apply, host.features, prior)
                fence.validate(db)
