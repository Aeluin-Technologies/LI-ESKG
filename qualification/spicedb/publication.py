"""Independent PostgreSQL sessions, real SpiceDB and a cold SQLite journal."""

import json
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import psycopg
from check import Owner, assignment, serve
from li_publication import Fence, Publisher, revoke
from li_splink import Refused
from li_splink.bridge import Plan, resolve, resume
from test_bridge import example


def connect():
    return psycopg.connect(autocommit=True, connect_timeout=5)


class Durable(unittest.TestCase):
    def test_persistent_approval_and_atomic_delivery(self) -> None:
        plan = replace(example(), accepted=(0, 0, 1))
        with serve() as spice, TemporaryDirectory() as home, connect() as admin:
            admin.execute(Path("providers/postgres/schema.sql").read_text())
            spice.provision(plan)
            file = Path(home) / "journal.sqlite"

            def fresh() -> Publisher:
                owner = Owner(spice, plan)

                @contextmanager
                def policy(p: Plan, prior: bytes | None):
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
            ready = Event()
            grant = next(g for g in Owner(spice, plan).grants if g.name == "influence")

            def contend():
                with connect() as writer:
                    self.assertFalse(
                        writer.execute(
                            "SELECT pg_try_advisory_lock(71017513)"
                        ).fetchone()[0]
                    )
                    ready.set()
                    revoke(
                        writer,
                        lambda: spice.write(False, assignment(plan.tenant, grant)),
                    )

            with ThreadPoolExecutor(max_workers=1) as pool:
                with fresh().hold(plan) as lease:
                    pending = pool.submit(contend)
                    self.assertTrue(ready.wait(8))
                    self.assertTrue(lease.check("recover", ""))
                    self.assertFalse(pending.done())
                pending.result(timeout=15)
            self.assertFalse(spice.has(plan.tenant, grant))
            with closing(sqlite3.connect(file)) as db, self.assertRaises(Refused):
                resume(db, fresh(), plan, deliver=True)
            with connect() as writer, self.assertRaises(TimeoutError):
                revoke(writer, lambda: (_ for _ in ()).throw(TimeoutError()))
            with connect() as reader, self.assertRaises(Refused):
                Fence.acquire(reader)
            print(
                "PostgreSQL durable approval, effect rollback, lost receipt, stale fence, blocked revocation and interrupted policy change verified"
            )


if __name__ == "__main__":
    unittest.main()
