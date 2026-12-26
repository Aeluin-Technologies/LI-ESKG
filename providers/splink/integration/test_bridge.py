"""Full Splink, native joint inference, restart and fenced delivery."""

import sqlite3
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path

from li_splink import Field, FuzzyCalibration, Record, Reference, Refused, Scope
from li_splink.bridge import (
    Definition,
    Plan,
    Session,
    Strategy,
    resolve,
    resume,
)


def example() -> Plan:
    return Plan(
        tenant="t1",
        issuer=("owner", "cluster", "workspace", "buyers"),
        view="private",
        epoch="1",
        scope=Scope(b"P" * 32, 1, 2),
        definition=Definition(
            "commit", "7", "deployment", "a" * 64, "b" * 64, "verified"
        ),
        operation="first",
        question="buyers",
        valid=(10, 70),
        roster=tuple(Reference(i, 2, bytes([i]) * 32) for i in (1, 2, 3)),
        model=FuzzyCalibration(
            11,
            12,
            13,
            0.02,
            Field(0.7, 0.01),
            Field(0.8, 0.04),
            name_near=Field(0.2, 0.03),
            population="pilot",
        ),
        refutation="Acquire independently verified registration dates.",
    )


class Authority:
    def __init__(self) -> None:
        self.denied = ""
        self.calls = 0
        self.effects: list[str] = []
        self.phases: list[str] = []

    @contextmanager
    def hold(self, plan: Plan) -> Iterator[Session]:
        if plan.tenant != "t1":
            raise Refused("tenant")
        yield Session(
            self.check, lambda scope: scope == plan.scope, self.replace
        )

    def check(self, phase: str, payload: str) -> bool:
        self.phases.append(phase)
        return phase != self.denied

    def replace(self, operation: str, timeline: str) -> bool:
        self.effects.append(operation)
        return True

    def extract(self, plan: Plan) -> tuple[Record, ...]:
        self.calls += 1
        return tuple(
            Record(r, "smith" if r.id < 3 else "stone", "110")
            for r in plan.roster
        )


class Bridge(unittest.TestCase):
    def test_denial_precedes_extraction(self) -> None:
        owner = Authority()
        with closing(sqlite3.connect(":memory:")) as db:
            for denied in ("extract", "recover"):
                owner.denied = denied
                with self.assertRaises(Refused):
                    resolve(db, owner, example(), owner.extract)
            self.assertEqual(owner.calls, 0)
            with self.assertRaises(Refused):
                resolve(
                    db, owner, replace(example(), tenant="other"), owner.extract
                )
            self.assertEqual(owner.calls, 0)

    def test_row_transformation_cannot_mask_prior_entries(self) -> None:
        """A customized result mapper must never hide an existing row."""
        owner, plan = Authority(), example()
        with closing(sqlite3.connect(":memory:")) as db:
            resolve(db, owner, plan, owner.extract)
            db.row_factory = lambda *_: None
            with self.assertRaises(Refused):
                resolve(db, owner, plan, owner.extract)
            self.assertEqual(owner.calls, 1)

    def test_sparse_receipt_is_not_an_empty_journal(self) -> None:
        owner = Authority()
        plan = replace(example(), accepted=(0, 0, 1))
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "private.db"
            with closing(sqlite3.connect(path)) as db:
                resolve(db, owner, plan, owner.extract, deliver=True)
                rows = db.execute(
                    "SELECT k,v FROM li_proposals ORDER BY k"
                ).fetchall()
                self.assertEqual(len(rows), 3)
                with db:
                    db.execute(
                        "DELETE FROM li_proposals WHERE k < ?", (rows[-1][0],)
                    )
            before = owner.calls
            with closing(sqlite3.connect(path)) as db:
                with self.assertRaises(Refused):
                    resolve(db, owner, plan, owner.extract, deliver=True)
                self.assertEqual(owner.calls, before)
                self.assertEqual(owner.effects, ["first"])
                self.assertEqual(
                    db.execute("SELECT k,v FROM li_proposals").fetchall(),
                    rows[-1:],
                )

    def test_reopen_and_recheck(self) -> None:
        owner, plan = Authority(), example()
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "private.db"
            with sqlite3.connect(path) as db:
                owner.denied = "publish"
                with self.assertRaises(Refused):
                    resolve(db, owner, plan, owner.extract)
                owner.denied = ""
                first = resolve(db, owner, plan, owner.extract)
                self.assertEqual(first.revision, 1)
                self.assertEqual(first.decision, "Hypothesis")
                self.assertEqual(len(first.partitions), 5)
                self.assertEqual(len(first.marginals), 3)
                self.assertAlmostEqual(sum(p for _, p in first.partitions), 1.0)
                self.assertFalse(owner.effects)
            db.close()
            with sqlite3.connect(path) as db:
                again = resolve(db, owner, plan, owner.extract)
                self.assertTrue(again.replayed)
                self.assertEqual(first.exchange, again.exchange)
                reviewed = replace(
                    plan,
                    operation="review",
                    previous="first",
                    accepted=(0, 0, 1),
                )
                owner.denied = "materialize"
                with self.assertRaises(Refused):
                    resolve(db, owner, reviewed, owner.extract, deliver=True)
                self.assertFalse(owner.effects)
                owner.denied = ""
                resolve(db, owner, reviewed, owner.extract, deliver=True)
                resolve(db, owner, reviewed, owner.extract, deliver=True)
                self.assertEqual(owner.effects, ["review"])
            db.close()

    def test_snapshot_and_realized_projection_are_immutable(self) -> None:
        owner, plan = Authority(), example()
        with closing(sqlite3.connect(":memory:")) as db:
            resolve(db, owner, plan, owner.extract)
            for stale in (
                replace(plan.scope, host_snapshot=2),
                replace(plan.scope, candidate_snapshot=3),
            ):
                with self.assertRaises(Refused):
                    resolve(
                        db, owner, replace(plan, scope=stale), owner.extract
                    )
            with self.assertRaises(Refused):
                resolve(
                    db,
                    owner,
                    plan,
                    lambda p: tuple(
                        replace(r, postcode="111") for r in owner.extract(p)
                    ),
                )

    def test_resume_requires_the_historical_pool(self) -> None:
        legacy = example()
        fixed = replace(legacy, pool="roster-llr/v2")
        for plan, changed in ((legacy, fixed), (fixed, legacy)):
            owner = Authority()
            with closing(sqlite3.connect(":memory:")) as db:
                first = resolve(db, owner, plan, owner.extract)
                self.assertIn(plan.pool, first.exchange)
                with self.assertRaises(Refused):
                    resume(db, owner, changed, deliver=True)
                self.assertEqual(
                    resume(db, owner, plan).exchange, first.exchange
                )
                self.assertEqual(owner.calls, 1)
                self.assertFalse(owner.effects)

    def test_resume_binds_the_original_manifest(self) -> None:
        """Native replay rejects manifest drift with a permissive host."""
        plan = example()
        changes = (
            replace(plan, roster=plan.roster[:-1]),
            replace(
                plan,
                roster=tuple(
                    replace(r, content_hash=b"R" * 32) if r.id == 3 else r
                    for r in plan.roster
                ),
            ),
            replace(plan, model=replace(plan.model, prior=0.03)),
            replace(plan, model=replace(plan.model, provider_id=31)),
            replace(plan, model=replace(plan.model, calibration_id=42)),
            replace(plan, model=replace(plan.model, model_version=22)),
            replace(plan, definition=replace(plan.definition, generation="8")),
            replace(plan, cannot_link=((0, 1),)),
            replace(plan, strategies=(Strategy("Document", 21, 17, 1, 1),)),
            replace(plan, valid=(10, 71)),
            replace(plan, scope=replace(plan.scope, candidate_snapshot=3)),
        )
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "journal.db"
            original = Authority()
            with closing(sqlite3.connect(path)) as db:
                first = resolve(db, original, plan, original.extract)
            reopened = Authority()
            with closing(sqlite3.connect(path)) as db:
                for index, changed in enumerate(changes):
                    with self.subTest(case=index):
                        reopened.phases.clear()
                        with self.assertRaises(Refused):
                            resume(db, reopened, changed)
                        self.assertIn("history", reopened.phases)
                        self.assertNotIn("transfer", reopened.phases)
                restored = resume(db, reopened, plan)
                self.assertTrue(restored.replayed)
                self.assertEqual(restored.exchange, first.exchange)
                self.assertEqual(reopened.effects, [])

    def test_outbox_does_not_depend_on_rerunning_splink(self) -> None:
        owner, plan = Authority(), replace(example(), accepted=(0, 0, 1))
        with closing(sqlite3.connect(":memory:")) as db:
            first = resolve(db, owner, plan, owner.extract)
            for _ in range(2):
                result = resume(db, owner, plan, deliver=True)
                self.assertEqual(result.exchange, first.exchange)
                self.assertTrue(result.replayed)
            self.assertEqual(owner.calls, 1)
            self.assertEqual(owner.effects, ["first"])
            with self.assertRaises(Refused):
                resume(
                    db, owner, replace(plan, accepted=(0, 1, 1)), deliver=True
                )

    def test_only_document_support_requires_a_real_supplemental_score(
        self,
    ) -> None:
        class Documents(Authority):
            @contextmanager
            def hold(self, plan: Plan) -> Iterator[Session]:
                yield Session(
                    self.check,
                    lambda scope: scope == plan.scope,
                    self.replace,
                    lambda: (((11,), (11,), ()),),
                )

        plan = replace(
            example(), strategies=(Strategy("Document", 21, 17, 1, 1),)
        )
        owner = Documents()

        def extract(p: Plan) -> tuple[Record, ...]:
            return tuple(
                Record(r, name, None)
                for r, name in zip(
                    p.roster, ("aaaaaaa", "bbbbbbb", "ccccccc"), strict=True
                )
            )

        with closing(sqlite3.connect(":memory:")) as db:
            result = resolve(db, owner, plan, extract)
            self.assertIn('"selectors":[21]', result.exchange)
            self.assertIn('"rule":"supplemental"', result.exchange)
            self.assertLess(result.marginals[0][2], 0.4)
            self.assertEqual(result.decision, "Hypothesis")
