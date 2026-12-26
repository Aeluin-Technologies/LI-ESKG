"""Profile selection crosses native admission and immutable journal replay."""

import json
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import licorne
from test_bridge import Authority, example

from li_splink import Refused
from li_splink.bridge import PartitionSpec, resolve, resume


class Profiles(unittest.TestCase):
    def test_default_is_unresolved_and_invalid_profiles_fail_closed(
        self,
    ) -> None:
        registry = licorne.partition_registry()
        self.assertIn("standard_entity_resolution", registry)
        for key in (
            "ordered-v1",
            "ep-v1",
            "mep-v1",
            "esc-geometric-v1",
            "kolchin-geometric-v1",
        ):
            self.assertIn(key, registry)
        owner = Authority()
        with closing(sqlite3.connect(":memory:")) as db:
            for spec in (
                PartitionSpec(),
                PartitionSpec("ep-v1", theta_ppm=1_000_000, discount_ppm=0),
                PartitionSpec("mep-v1", lambda_ppm=0, discount_ppm=0),
                PartitionSpec(
                    "esc-geometric-v1", success_ppm=500_000, theta_ppm=5
                ),
                PartitionSpec(
                    "esc-geometric-v1",
                    profile="longitudinal_identity",
                    success_ppm=500_000,
                ),
            ):
                with self.assertRaises(Refused):
                    resolve(
                        db,
                        owner,
                        replace(example(), partition=spec, accepted=(0, 0, 1)),
                        owner.extract,
                        deliver=True,
                    )
        self.assertEqual(owner.calls, 0)
        self.assertEqual(owner.effects, [])

    def test_identical_evidence_and_cold_historical_replay(self) -> None:
        owner = Authority()
        mep = PartitionSpec("mep-v1", lambda_ppm=1_000_000, discount_ppm=0)
        esc = PartitionSpec("esc-geometric-v1", success_ppm=500_000)
        original = replace(example(), partition=mep)
        changed = replace(original, partition=esc)
        correction = replace(
            changed, operation="new-prior", previous=original.operation
        )
        with TemporaryDirectory() as home:
            path = Path(home) / "journal.sqlite"
            with closing(sqlite3.connect(path)) as db:
                a = resolve(db, owner, original, owner.extract)
                self.assertIn("mep-v1", a.exchange)
                with self.assertRaises(Refused):
                    resolve(db, owner, changed, owner.extract)
                self.assertEqual(owner.calls, 1)
                b = resolve(db, owner, correction, owner.extract)
                self.assertNotEqual(a.marginals, b.marginals)
                self.assertEqual(
                    json.loads(a.exchange)["proposal"]["basis"]["scores"],
                    json.loads(b.exchange)["proposal"]["basis"]["scores"],
                )
                self.assertEqual(
                    (a.decision, b.decision), ("Hypothesis", "Hypothesis")
                )
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(
                    resume(db, owner, original).exchange, a.exchange
                )
                self.assertEqual(
                    resume(db, owner, correction).exchange, b.exchange
                )
                for wrong in (
                    changed,
                    replace(original, partition=None),
                    replace(original, partition=replace(mep, lambda_ppm=9)),
                ):
                    with self.assertRaises(Refused):
                        resume(db, owner, wrong, deliver=True)
            self.assertEqual(owner.calls, 2)
            self.assertEqual(owner.effects, [])

    def test_exact_review_reports_asymmetry_and_abstention(self) -> None:
        selection = PartitionSpec(
            "ep-v1",
            profile="general_clustering",
            theta_ppm=1_000_000,
            discount_ppm=0,
        )
        request: dict[str, object] = {
            "selection": selection.wire(),
            "n": 2,
            "pairs": [],
            "merge_cost": 4,
            "defer": 1.0,
        }
        tie = json.loads(licorne.partition_review(json.dumps(request)))
        self.assertIsNone(tie["decisions"]["map"]["recommendation"])
        self.assertEqual(tie["decisions"]["map"]["optional"], [[0, 1]])
        self.assertEqual(tie["decisions"]["asymmetric"]["forced"], [])
        for invalid in (
            {"n": 7},
            {"merge_cost": 0},
            {"defer": 2.0},
            {
                "selection": {
                    "profile": "general_clustering",
                    "prior": {
                        "family": "ep-v2",
                        "theta_ppm": 1,
                        "discount_ppm": 0,
                    },
                }
            },
            {"pairs": [[0, 1, 1.0], [0, 1, 1.0]]},
        ):
            with self.assertRaises(ValueError):
                licorne.partition_review(json.dumps(request | invalid))
