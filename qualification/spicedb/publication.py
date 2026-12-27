"""Independent PostgreSQL sessions, real SpiceDB and a cold SQLite journal."""

import json
import sqlite3
import unittest
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from multiprocessing import get_context
from multiprocessing.synchronize import Event
from pathlib import Path
from tempfile import TemporaryDirectory

import psycopg
from check import Owner, Spice, assignment, serve
from handoff import controlled_handoff
from li_publication import Database, Fence, Publisher, revoke
from li_splink import Refused
from li_splink.bridge import Plan, Session, resolve, resume
from test_bridge import example


def connect() -> Database:
    return psycopg.connect(autocommit=True, connect_timeout=5)


def contend(spice: Spice, edge: dict[str, object], ready: Event) -> None:
    """A distinct process with its own PostgreSQL and SpiceDB clients."""
    with connect() as writer:
        row = writer.execute("SELECT pg_try_advisory_lock(71017513)").fetchone()
        if row != (False,):
            raise AssertionError("lease missing")
        ready.set()
        revoke(writer, lambda: spice.write(False, edge))


class Durable(unittest.TestCase):
    def test_persistent_approval_and_atomic_delivery(self) -> None:
        plan = replace(example(), accepted=(0, 0, 1))
        with serve() as spice, TemporaryDirectory() as home, connect() as admin:
            admin.execute(Path("providers/postgres/schema.sql").read_text())
            spice.provision(plan)
            file = Path(home) / "journal.sqlite"

            def fresh(plan: Plan = plan) -> Publisher:
                owner = Owner(spice, plan)

                @contextmanager
                def policy(p: Plan, prior: bytes | None) -> Iterator[Session]:
                    if prior is not None:
                        owner.approved[p.operation] = prior
                    with owner.hold(p) as session:
                        yield session

                return Publisher(
                    connect,
                    "private-resolution",
                    lambda p: p == plan and owner.permitted("recover"),
                    policy,
                )

            def count(table: str) -> int:
                from psycopg import sql

                return admin.execute(
                    sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))
                ).fetchone()[0]

            with closing(sqlite3.connect(file)) as db:
                original = resolve(db, fresh(), plan, Owner(spice, plan).extract)
            self.assertEqual(count("li_approval"), 1)
            self.assertEqual(count("li_visible"), 0)
            admin.execute(
                "ALTER TABLE li_visible ADD CONSTRAINT interrupt CHECK(false)"
            )
            with closing(sqlite3.connect(file)) as db, self.assertRaises(Refused):
                resume(db, fresh(), plan, deliver=True)
            self.assertEqual(count("li_effect"), 0)
            self.assertEqual(count("li_visible"), 0)
            admin.execute("ALTER TABLE li_visible DROP CONSTRAINT interrupt")
            # A committed effect followed by a failed independent SQLite receipt.
            with closing(sqlite3.connect(file)) as db:
                db.execute("PRAGMA query_only=ON")
                with self.assertRaises(Refused):
                    resume(db, fresh(), plan, deliver=True)
            self.assertEqual(count("li_effect"), 1)
            self.assertEqual(count("li_visible"), 1)
            with closing(sqlite3.connect(file)) as db:
                self.assertEqual(
                    resume(db, fresh(), plan, deliver=True).exchange, original.exchange
                )
            self.assertEqual(count("li_effect"), 1)
            value = admin.execute("SELECT payload FROM li_visible").fetchone()[0]
            self.assertEqual(
                json.loads(value)[0]["proposal"],
                json.loads(original.exchange)["proposal"],
            )
            with connect() as db:
                old = Fence.acquire(db)
            with connect() as db:
                Fence.acquire(db)
                with self.assertRaises(Refused):
                    old.validate(db)
            with connect() as db, db.transaction(), self.assertRaises(Refused):
                Fence.acquire(db)
            with replace(fresh(), purpose="different").hold(plan) as lease:
                self.assertIsNone(lease.publication)
            with closing(sqlite3.connect(file)) as db, self.assertRaises(Refused):
                resume(db, replace(fresh(), purpose="different"), plan, deliver=True)
            with (
                self.assertRaises(Refused),
                replace(fresh(), authorize=lambda p: True).hold(
                    replace(plan, epoch="2")
                ),
            ):
                self.fail("reused operation under a different plan")
            attempted = False
            with (
                closing(connect()) as lost,
                self.assertRaises(psycopg.OperationalError),
                replace(fresh(), connect=lambda: lost).hold(plan) as lease,
            ):
                approved = lease.publication
                if approved is None:
                    self.fail("approval missing")
                payload = "[" + approved.decode() + "," + value.decode() + "]"
                self.assertTrue(lease.check("materialize", payload))
                self.assertEqual(
                    admin.execute(
                        "SELECT pg_terminate_backend(%s,5000)",
                        (lost.info.backend_pid,),
                    ).fetchone(),
                    (True,),
                )
                with connect() as successor:
                    Fence.acquire(successor)
                attempted = True
                lease.replace(plan.operation, value.decode())
                self.fail("stale publication")
            self.assertTrue(attempted)
            self.assertEqual(count("li_effect"), 1)
            other = replace(plan, tenant="t2")
            spice.provision(other)
            with fresh(other).hold(other) as lease:
                self.assertIsNone(lease.publication)
            with closing(sqlite3.connect(Path(home) / "other.sqlite")) as db:
                resolve(
                    db, fresh(other), other, Owner(spice, other).extract, deliver=True
                )
                with self.assertRaises(Refused):
                    resume(db, fresh(), plan, deliver=True)
            self.assertEqual(count("li_visible"), 2)
            self.assertEqual(count("li_approval"), 2)
            grant = next(g for g in Owner(spice, plan).grants if g.name == "influence")
            ctx = get_context("spawn")
            ready = ctx.Event()
            pending = ctx.Process(
                target=contend, args=(spice, assignment(plan.tenant, grant), ready)
            )
            with fresh().hold(plan) as lease:
                pending.start()
                self.assertTrue(ready.wait(8))
                self.assertTrue(lease.check("recover", ""))
                self.assertTrue(pending.is_alive())
            pending.join(timeout=20)
            self.assertEqual(pending.exitcode, 0)
            self.assertFalse(spice.has(plan.tenant, grant))
            with closing(sqlite3.connect(file)) as db, self.assertRaises(Refused):
                resume(db, fresh(), plan, deliver=True)
            with closing(sqlite3.connect(Path(home) / "other.sqlite")) as db:
                resume(db, fresh(other), other, deliver=True)
            self.assertEqual(count("li_effect"), 2)
            with connect() as writer, self.assertRaises(TimeoutError):
                revoke(writer, lambda: (_ for _ in ()).throw(TimeoutError()))
            with connect() as reader, self.assertRaises(Refused):
                Fence.acquire(reader)
            print(
                "PostgreSQL durable approval, effect rollback, lost receipt, stale fence, backend termination, cross-process revocation and interrupted policy change verified"
            )

        controlled_handoff()


if __name__ == "__main__":
    unittest.main()
