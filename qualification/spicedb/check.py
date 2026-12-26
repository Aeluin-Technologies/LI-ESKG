"""Isolated integration with real SpiceDB, Splink, Licorne and SQLite."""

import json
import os
import secrets
import socket
import sqlite3
import subprocess
import time
import unittest
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock

from anchor import DIGESTS, anchor
from li_splink import Record, Refused, Scope
from li_splink.bridge import Plan, Session, Strategy, resolve, resume
from test_bridge import example


class Qualification(unittest.TestCase):
    def test_revocation_waits_for_the_entire_local_lease(self) -> None:
        """One cooperating writer contends from extraction through delivery."""
        plan = replace(
            example(),
            strategies=(Strategy("Document", 21, 17, 1, 1),),
            accepted=(0, 0, 1),
        )
        lease = Lock()
        contended = Event()
        phases: list[str] = []
        feature_pin = sha256(b'[{"Document":[[11],[],[11]]}]').hexdigest()

        class LockedOwner(Owner):
            postcodes = ("110", "110", "220")

            @contextmanager
            def hold(self, plan: Plan) -> Iterator[Session]:
                with lease, super().hold(plan) as session:

                    def check(phase: str, payload: str) -> bool:
                        phases.append(phase)
                        if phase == "extract" and payload == feature_pin:
                            return self.permitted(phase)
                        return session.check(phase, payload)

                    yield replace(
                        session,
                        check=check,
                        features=lambda: (((11,), (), (11,)),),
                    )

        with serve() as spice, ThreadPoolExecutor(max_workers=1) as pool:
            spice.provision(plan)
            owner = LockedOwner(spice, plan)
            grant = next(g for g in owner.grants if g.name == "influence")

            def revoke() -> None:
                if lease.acquire(blocking=False):
                    lease.release()
                    raise AssertionError("extraction outside the lease")
                contended.set()
                with lease:
                    self.assertEqual(owner.effects, [plan.operation])
                    spice.write(False, assignment(plan.tenant, grant))
                    self.assertFalse(spice.has(plan.tenant, grant))

            def extract(p: Plan) -> tuple[Record, ...]:
                pending.append(pool.submit(revoke))
                if not contended.wait(timeout=10):
                    raise RuntimeError("no concurrent revocation")
                return owner.extract(p)

            pending: list[Future[None]] = []
            with closing(sqlite3.connect(":memory:")) as db:
                first = resolve(db, owner, plan, extract, deliver=True)
                (writer,) = pending
                writer.result(timeout=15)
                self.assertIn("publish", phases)
                self.assertIn('"rule":"supplemental"', first.exchange)
                self.assertIn('"selectors":[21]', first.exchange)
                self.assertEqual(
                    phases[-3:], ["transfer", "history", "materialize"]
                )
                with self.assertRaises(Refused):
                    resume(db, owner, plan, deliver=True)
                self.assertEqual(owner.denial, ("transfer", "influence"))
                with self.assertRaises(Refused):
                    resolve(db, owner, plan, owner.extract)
                self.assertEqual(owner.denial, ("extract", "influence"))
                self.assertEqual(owner.extracted, 1)
                self.assertEqual(owner.effects, [plan.operation])

    def test_identity_hypothesis_exchange(self) -> None:
        """An offline consumer must receive the authorized joint law intact."""
        initial = anchor(corrected=False)
        corrected = anchor(corrected=True)
        with serve() as spice, TemporaryDirectory() as home:
            path = Path(home) / "study.db"
            spice.provision(initial)
            owner = Owner(spice, initial, corrected)
            for revision, plan in enumerate((initial, corrected), 1):
                with closing(sqlite3.connect(path)) as db:
                    first = resolve(db, owner, plan, owner.extract)
                with closing(sqlite3.connect(path)) as db:
                    for grant in ("row-3", "influence", "export"):
                        owner.revoke_at("transfer", grant)
                        with self.assertRaises(Refused):
                            resume(db, owner, plan)
                        self.assertEqual(owner.denial, ("transfer", grant))
                        owner.restore()
                    restored = resume(db, owner, plan)
                self.assertEqual(owner.extracted, revision)
                self.assertEqual(owner.effects, [])
                self.assertTrue(restored.replayed)
                self.assertEqual(restored.revision, revision)
                self.assertEqual(restored.exchange, first.exchange)
                self.assertEqual(restored.decision, "Hypothesis")
                self.assertCountEqual(
                    [labels for labels, _ in restored.partitions],
                    [[0, 1, 0], [0, 1, 1], [0, 1, 2]],
                )
                raw = restored.exchange.encode()
                self.assertEqual(sha256(raw).hexdigest(), DIGESTS[revision])
                output = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
                if output:
                    (Path(output) / f"anchor-{revision}.json").write_bytes(raw)

    def test_scoped_revisions(self) -> None:
        first = example()
        second = replace(first, tenant="t2", scope=Scope(b"Q" * 32, 1, 2))
        review = replace(
            first, operation="review", previous="first", accepted=(0, 0, 1)
        )
        with serve() as spice, TemporaryDirectory() as home:
            path = Path(home) / "joint.db"
            for plan in (first, second):
                spice.provision(plan)
            for actor, foreign in ((first, second), (second, first)):
                for grant in grants(foreign):
                    self.assertFalse(spice.has(actor.tenant, grant))
            a = Owner(spice, first, review)
            b = Owner(spice, second)
            with closing(sqlite3.connect(path)) as db:
                with self.assertRaises(Refused):
                    resolve(db, a, second, a.extract)
                self.assertEqual(a.extracted, 0)
                for phase, right in [
                    ("recover", "row-1"),
                    ("extract", "row-2"),
                    ("extract", "contribute"),
                    ("extract", "influence"),
                    ("publish", "influence"),
                    ("transfer", "export"),
                ]:
                    a.revoke_at(phase, right)
                    with self.assertRaises(Refused):
                        resolve(db, a, first, a.extract)
                    self.assertEqual(a.denial, (phase, right))
                    if phase in ("recover", "extract"):
                        self.assertEqual(a.extracted, 0)
                    if phase == "publish":
                        self.assertEqual(a.extracted, 1)
                        self.assertNotIn(first.operation, a.approved)
                        self.assertEqual(
                            db.execute(
                                "SELECT COUNT(*) FROM li_proposals"
                            ).fetchone(),
                            (0,),
                        )
                    a.restore()
                self.assertEqual(a.effects, [])
                other = resolve(db, b, second, b.extract)
                self.assertEqual(other.revision, 1)
                self.assertFalse(other.replayed)
            with closing(sqlite3.connect(path)) as db:
                original = resolve(db, a, first, a.extract)
                self.assertTrue(original.replayed)
                self.assertEqual(original.revision, 1)
                self.assertNotEqual(original.exchange, other.exchange)
                self.assertEqual(original.decision, "Hypothesis")
                self.assertEqual(len(original.partitions), 5)
                a.revoke_at("materialize", "materialize")
                with self.assertRaises(Refused):
                    resolve(db, a, review, a.extract, deliver=True)
                self.assertEqual(a.denial, ("materialize", "materialize"))
                self.assertEqual(a.effects, [])
                self.assertEqual(
                    resolve(db, b, second, b.extract).exchange, other.exchange
                )
                a.restore()
            before = a.extracted
            for _ in range(2):
                with closing(sqlite3.connect(path)) as db:
                    committed = resume(db, a, review, deliver=True)
                    self.assertEqual(a.extracted, before)
                    self.assertTrue(committed.replayed)
                    self.assertEqual(committed.revision, 2)
                    self.assertEqual(committed.decision, "Accept")
                    self.assertEqual(a.effects, ["review"])
            self.assertEqual(b.effects, [])
            print(
                "SpiceDB v1.56.2, 2 tenants, 7 revocations, 1 replacement, "
                f"{spice.checks} fully consistent checks"
            )


LOOPBACK = "127.0.0.1"
SCHEMA = "62d318c2170574db11802fb5741bba28cd3c5bdb9ca3e91b22a7a385ab816e49"


@contextmanager
def serve() -> Iterator["Spice"]:
    """Start one in-memory authority in the isolated remote action."""
    schema = Path("gol-source/schema.zed").read_bytes()
    if sha256(schema).hexdigest() != SCHEMA:
        raise RuntimeError("unapproved schema")
    with socket.socket() as http, socket.socket() as grpc:
        http.bind((LOOPBACK, 0))
        grpc.bind((LOOPBACK, 0))
        http_port = int(http.getsockname()[1])
        grpc_port = int(grpc.getsockname()[1])
    secret = secrets.token_hex(32)
    process = subprocess.Popen(
        [
            "spicedb",
            "serve",
            "--datastore-engine=memory",
            f"--grpc-addr={LOOPBACK}:{grpc_port}",
            "--http-enabled",
            f"--http-addr={LOOPBACK}:{http_port}",
            "--metrics-enabled=false",
            "--telemetry-endpoint=",
            "--skip-release-check",
        ],
        env={"SPICEDB_GRPC_PRESHARED_KEY": secret, "PATH": os.environ["PATH"]},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        service = Spice(http_port, secret)
        for _ in range(150):
            if process.poll() is not None:
                raise RuntimeError("isolated SpiceDB failed to start")
            try:
                service.post("schema/write", {"schema": schema.decode()})
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError("SpiceDB readiness")
        yield service
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


@dataclass(frozen=True)
class Grant:
    """One named capability on an exact synthetic object."""

    name: str
    kind: str
    resource: str
    permission: str
    relation: str


def grants(plan: Plan) -> tuple[Grant, ...]:
    t = plan.tenant
    return (
        *(
            Grant(f"row-{r.id}", "raw", f"{t}/row-{r.id}", "view", "reader")
            for r in plan.roster
        ),
        Grant("model", "raw", f"{t}/model", "view", "reader"),
        Grant(
            "contribute", "gol_resource", f"{t}/proposal", "write", "writers"
        ),
        Grant(
            "influence", "gol_resource", f"{t}/proposal", "execute", "executors"
        ),
        Grant("export", "gol_resource", f"{t}/proposal", "transfer", "readers"),
        Grant("materialize", "entity_state", f"{t}/buyers", "edit", "editor"),
    )


def ref(kind: str, key: str) -> dict[str, str]:
    return {"objectType": kind, "objectId": key}


def link(
    kind: str, resource: str, relation: str, subject: str, key: str
) -> dict[str, object]:
    return {
        "resource": ref(kind, resource),
        "relation": relation,
        "subject": {"object": ref(subject, key)},
    }


def assignment(tenant: str, g: Grant) -> dict[str, object]:
    return link(g.kind, g.resource, g.relation, "user", f"{tenant}/operator")


class Spice:
    """Sole writer and fully consistent reader in the remote worker."""

    def __init__(self, port: int, token: str) -> None:
        self.port = port
        self._key = token
        self.checks = 0

    def post(self, path: str, body: dict[str, object]) -> object:
        with closing(HTTPConnection(LOOPBACK, self.port, timeout=3)) as conn:
            conn.request(
                "POST",
                "/v1/" + path,
                json.dumps(body),
                {
                    "Authorization": "Bearer " + self._key,
                    "Content-Type": "application/json",
                },
            )
            response = conn.getresponse()
            if response.status == 503:
                raise ConnectionError
            if response.status != 200:
                raise RuntimeError(
                    f"SpiceDB {path} failed with {response.status}"
                )
            result: object = json.loads(response.read(65536))
            return result

    def write(self, add: bool, *edges: dict[str, object]) -> None:
        operation = "OPERATION_TOUCH" if add else "OPERATION_DELETE"
        response = self.post(
            "relationships/write",
            {
                "updates": [
                    {"operation": operation, "relationship": r} for r in edges
                ]
            },
        )
        match response:
            case {"writtenAt": {"token": str(token)}} if token:
                return
            case _:
                raise RuntimeError("unconfirmed relation write")

    def provision(self, plan: Plan) -> None:
        t = plan.tenant
        registered = grants(plan)
        self.write(
            True,
            link("tenant", t, "member", "user", f"{t}/operator"),
            link("ontology", f"{t}/li-identity", "parent", "tenant", t),
            link(
                "ontology",
                f"{t}/li-identity",
                "editor",
                "user",
                f"{t}/operator",
            ),
            link("gol_resource", f"{t}/proposal", "scope", "tenant", t),
            link(
                "gol_resource",
                f"{t}/proposal",
                "ontology",
                "ontology",
                f"{t}/li-identity",
            ),
            link(
                "gol_resource", f"{t}/proposal", "source", "raw", f"{t}/model"
            ),
            link("entity_state", f"{t}/buyers", "parent", "tenant", t),
            *(
                link(g.kind, g.resource, "parent", "tenant", t)
                for g in registered
                if g.kind == "raw"
            ),
            *(assignment(t, g) for g in registered),
        )
        if not all(self.has(t, g) for g in registered):
            raise RuntimeError("incomplete qualification grants")

    def has(self, tenant: str, grant: Grant) -> bool:
        response = self.post(
            "permissions/check",
            {
                "resource": ref(grant.kind, grant.resource),
                "permission": grant.permission,
                "subject": {"object": ref("user", f"{tenant}/operator")},
                "consistency": {"fullyConsistent": True},
            },
        )
        match response:
            case {
                "checkedAt": {"token": str(token)},
                "permissionship": str(verdict),
            } if token:
                self.checks += 1
                if verdict == "PERMISSIONSHIP_HAS_PERMISSION":
                    return True
                if verdict == "PERMISSIONSHIP_NO_PERMISSION":
                    return False
        raise RuntimeError("indeterminate permission")


class Owner:
    """One tenant actor, sealed plans and one synchronous test lease."""

    postcodes: tuple[str, str, str] = ("110", "110", "110")

    def __init__(self, spice: Spice, base: Plan, *reviews: Plan) -> None:
        self.spice = spice
        self.base = base
        self.plans = (base, *reviews)
        self.grants = grants(base)
        self.trigger: tuple[str, Grant] | None = None
        self.denial: tuple[str, str] | None = None
        self.effects: list[str] = []
        self.extracted = 0
        self.approved: dict[str, bytes] = {}

    def revoke_at(self, phase: str, right: str) -> None:
        self.denial = None
        self.trigger = (phase, next(g for g in self.grants if g.name == right))

    def restore(self) -> None:
        if self.trigger is None:
            raise RuntimeError("no prior revocation")
        _, g = self.trigger
        self.spice.write(True, assignment(self.base.tenant, g))
        self.trigger = None

    def names(self, plan: Plan) -> tuple[str, str, str]:
        if plan == anchor(corrected=False):
            return ("arden", "stone", "arden")
        if plan == anchor(corrected=True):
            return ("arden", "stone", "stone")
        if plan.question != "buyers":
            raise Refused("unregistered projection")
        return ("smith", "smith", "stone")

    def extract(self, plan: Plan) -> tuple[Record, ...]:
        self.extracted += 1
        return tuple(
            Record(r, name, code)
            for r, name, code in zip(
                plan.roster, self.names(plan), self.postcodes, strict=True
            )
        )

    def permitted(self, phase: str) -> bool:
        if phase not in {
            "recover",
            "history",
            "extract",
            "publish",
            "transfer",
            "materialize",
        }:
            return False
        t = self.base.tenant
        if self.trigger is not None and self.trigger[0] == phase:
            self.spice.write(False, assignment(t, self.trigger[1]))
        for g in self.grants:
            if phase in ("recover", "history") and g.kind != "raw":
                continue
            if g.name == "materialize" and phase != "materialize":
                continue
            if g.name == "export" and phase not in ("transfer", "materialize"):
                continue
            if not self.spice.has(t, g):
                self.denial = (phase, g.name)
                return False
        return True

    @contextmanager
    def hold(self, plan: Plan) -> Iterator[Session]:
        if plan not in self.plans or plan.tenant != self.base.tenant:
            raise Refused("unregistered plan")
        prior = self.approved.get(plan.operation)
        published: object = None
        replacement: object = None

        def check(phase: str, payload: str) -> bool:
            nonlocal published, replacement
            if not self.permitted(phase):
                return False
            if phase == "extract" and payload:
                # The preapproved roster and canonical values are fixed
                # independently of the records supplied by the extractor.
                expected = sha256()
                for r, name, code in zip(
                    plan.roster, self.names(plan), self.postcodes, strict=True
                ):
                    row = [r.id, r.source, r.content_hash.hex(), name, code]
                    expected.update(
                        json.dumps(row, separators=(",", ":")).encode()
                    )
                    expected.update(b"\n")
                return secrets.compare_digest(payload, expected.hexdigest())
            if phase in ("recover", "history", "extract"):
                return payload == ""
            if prior is not None and published is None:
                published = json.loads(prior)
            value: object = json.loads(payload)
            match phase, value:
                case "publish", {
                    "operation": {"tenant": str(t), "key": str(k)},
                    "question": {"key": str(q)},
                }:
                    if (t, k, q) != (
                        plan.tenant,
                        plan.operation,
                        plan.question,
                    ):
                        return False
                    raw = payload.encode()
                    if self.approved.setdefault(plan.operation, raw) != raw:
                        return False
                    published = value
                    return True
                case "transfer", {
                    "profile": "li/identity-proposal/v1",
                    "proposal": p,
                }:
                    return published is not None and p == published
                case "materialize", [
                    p,
                    [{"from": start, "until": end, "proposal": s}],
                ]:
                    if (
                        published is None
                        or published != p
                        or p != s
                        or (start, end) != plan.valid
                        or not plan.accepted
                    ):
                        return False
                    replacement = [{"from": start, "until": end, "proposal": s}]
                    return True
                case _:
                    return False

        def apply(operation: str, timeline: str) -> bool:
            if (
                replacement is None
                or operation != plan.operation
                or json.loads(timeline) != replacement
            ):
                return False
            self.effects.append(operation)
            return True

        yield Session(
            check, lambda scope: scope == plan.scope, apply, publication=prior
        )


if __name__ == "__main__":
    unittest.main()
