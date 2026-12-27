"""Small differential checks against Splink 5's DuckDB engine."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from test_adapter import SCOPE, active, record

from li_splink import (
    Field,
    FuzzyCalibration,
    Refused,
    estimate,
    predict_batch,
    predict_incremental,
)

MODEL = FuzzyCalibration(
    1,
    2,
    3,
    0.01,
    Field(0.7, 0.01),
    Field(0.8, 0.05),
    True,
    name_near=Field(0.2, 0.03),
    population="example",
)
ROWS = (
    record(5, "prestwick", "B"),
    record(3, "prestwick", None),
    record(7, "preston", "A"),
    record(1, "prestwic", None),
    record(9, "westwick", "A"),
    record(2, None, None),
    record(8, "prestwick", "B"),
)
TRAIN = (
    (record(101, "london", "A"), 1),
    (record(102, "london", "A"), 1),
    (record(103, "dublin", "B"), 2),
    (record(104, "dublinn", "B"), 2),
    (record(105, "oslo", "C"), 3),
    (record(106, "rome", "D"), 3),
    (record(107, "london", "B"), 4),
    (record(108, "dublin", "D"), 5),
)


class Fuzzy(unittest.TestCase):
    def test_scoring_and_counts(self) -> None:
        result = predict_batch(SCOPE, ROWS, MODEL, active)
        edges = {(p.left.id, p.right.id): p for p in result.pairs}
        self.assertEqual(len(result.pairs), sum(result.rule_counts))
        self.assertEqual(edges[1, 5].rule, "prefix")
        self.assertEqual(edges[5, 9].rule, "suffix")
        self.assertEqual(edges[5, 8].rule, "name")
        self.assertEqual(edges[7, 9].rule, "postcode")
        self.assertAlmostEqual(
            edges[1, 5].weight, math.log2((0.01 / 0.99) * (0.2 / 0.03))
        )
        self.assertNotIn(2, {i for edge in edges for i in edge})
        self.assertEqual(
            result, predict_batch(SCOPE, ROWS[::-1], MODEL, active, chunks=2)
        )

    def test_incremental_is_exact_slice_of_current_batch(self) -> None:
        for tf in (False, True):
            model = replace(MODEL, name_frequency_adjustment=tf)
            batch = predict_batch(SCOPE, ROWS, model, active)
            for i in (0, 3, 6, 7):
                delta = predict_incremental(
                    SCOPE, ROWS[:i], ROWS[i:], model, active
                )
                ids = {r.observation.id for r in ROWS[i:]}
                self.assertEqual(delta.incoming_ids, tuple(sorted(ids)))
                self.assertEqual(
                    delta.pairs,
                    tuple(
                        p
                        for p in batch.pairs
                        if p.left.id in ids or p.right.id in ids
                    ),
                )
                self.assertEqual(len(delta.pairs), sum(delta.rule_counts))
                self.assertNotEqual(
                    batch.projection_sha256, delta.projection_sha256
                )

    def test_native_training_is_scoped_and_uncontaminated(self) -> None:
        scope = replace(SCOPE, pin=b"T" * 32)
        fit = estimate(scope, TRAIN, MODEL, lambda s: s == scope)
        self.assertEqual(
            fit, estimate(scope, TRAIN[::-1], MODEL, lambda _: True)
        )
        self.assertAlmostEqual(fit.prior, 3 / 28)
        self.assertAlmostEqual(fit.name.m, 1 / 3)
        self.assertAlmostEqual(fit.name_near.m, 1 / 3)
        self.assertAlmostEqual(fit.postcode.m, 2 / 3)
        self.assertAlmostEqual(fit.name.u, 3 / 25)
        self.assertAlmostEqual(fit.name_near.u, 1 / 25)
        with self.assertRaises(Refused):
            predict_batch(SCOPE, ROWS, fit, active)
        with self.assertRaises(Refused):
            predict_batch(SCOPE, (TRAIN[0][0],), fit, lambda _: True)
        result = predict_batch(SCOPE, ROWS, fit, lambda _: True)
        self.assertTrue(result.pairs)
        with self.assertRaises(Refused):
            estimate(scope, TRAIN[:2], MODEL, lambda _: True)

    def test_complete_atomic_authorized_and_bounded(self) -> None:
        with patch("li_splink.fuzzy._project") as project:
            with self.assertRaises(Refused):
                predict_batch(SCOPE, ROWS, MODEL, lambda _: False)
            project.assert_not_called()
        for bad in (
            replace(MODEL, name_near=Field(0.4, 0.1)),
            replace(MODEL, name_near=Field(math.nan, 0.1)),
            replace(MODEL, population=""),
        ):
            with self.assertRaises(Refused):
                predict_batch(SCOPE, ROWS, bad, active)
        with self.assertRaises(Refused):
            predict_incremental(SCOPE, ROWS, ROWS[:1], MODEL, active)
        checks = iter((True, False))
        with self.assertRaises(Refused):
            predict_batch(SCOPE, ROWS, MODEL, lambda _: next(checks))
        with patch("li_splink.fuzzy._score", return_value=()):
            with self.assertRaisesRegex(Refused, "incomplete"):
                predict_batch(SCOPE, ROWS, MODEL, active)
        sparse = tuple(record(i, None, str(i)) for i in range(300))
        self.assertEqual(predict_batch(SCOPE, sparse, MODEL, active).pairs, ())
        with self.assertRaises(Refused):
            predict_batch(SCOPE, sparse * 8, MODEL, active)

    def test_native_union_matches_independent_keys(self) -> None:
        from itertools import combinations
        from random import Random

        for seed in range(3):
            rng = Random(seed)
            records = tuple(
                record(
                    i,
                    rng.choice(
                        (
                            "élève x",
                            "w élève",
                            "y élève z",
                            "élèv",
                            None,
                            "",
                            "hôte",
                            "w hôte",
                            "x",
                            "x a",
                        )
                    ),
                    rng.choice((None, "", "A", "B", "C")),
                )
                for i in range(12)
            )
            expected: dict[tuple[int, int], str] = {}
            for a, b in combinations(records, 2):
                x, y = a.name or "", b.name or ""
                if x and x == y:
                    rule = "name"
                elif a.postcode and a.postcode == b.postcode:
                    rule = "postcode"
                elif x and x[:4] == y[:4]:
                    rule = "prefix"
                elif x and x[-4:] == y[-4:]:
                    rule = "suffix"
                else:
                    tx = max(x.split(), default="", key=len)
                    ty = max(y.split(), default="", key=len)
                    if len(tx) < 4 or tx != ty:
                        continue
                    rule = "token"
                expected[a.observation.id, b.observation.id] = rule
            result = predict_batch(SCOPE, records, MODEL, active, chunks=2)
            self.assertEqual(
                {(e.left.id, e.right.id): e.rule for e in result.pairs},
                expected,
            )

    def test_no_training_defaults_and_no_downgrade(self) -> None:
        from li_splink import predict
        from li_splink.adapter import Rejection

        with self.assertRaises(Refused):
            predict(SCOPE, ROWS, MODEL, active)
        with self.assertRaises(Refused):
            estimate(SCOPE, TRAIN[:6], MODEL, active)
        with self.assertRaises(Refused):
            estimate(SCOPE, (*TRAIN, (record(49, None, "A"), 4)), MODEL, active)

        def fail(_: object) -> bool:
            raise Rejection("private")

        with self.assertRaises(Refused) as failure:
            predict_batch(SCOPE, ROWS, MODEL, fail)
        self.assertNotIn("private", str(failure.exception))

    def test_pair_limit_precedes_scoring(self) -> None:
        dense = tuple(record(i, "a", None) for i in range(370))
        with (
            patch("li_splink.fuzzy._score") as score,
            self.assertRaisesRegex(Refused, "budget"),
        ):
            predict_batch(SCOPE, dense, MODEL, active)
        score.assert_not_called()
