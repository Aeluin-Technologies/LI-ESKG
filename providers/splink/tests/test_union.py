"""Rescore integrated candidates without changing the structured model."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from test_adapter import SCOPE, active, record
from test_fuzzy import MODEL, TRAIN

from li_splink import Refused, estimate, predict_batch
from li_splink.union import predict_union

ROWS = (
    record(50, "alpha", "A"),
    record(10, "alpha", "B"),
    record(20, "beta", "C"),
    record(30, None, None),
    record(40, "gamma", "D"),
)
PAIRS = ((0, 4), (0, 1), (2, 4))


class Union(unittest.TestCase):
    def test_native_tf_matches_original_and_all_extras_are_scored(self) -> None:
        for tf in (False, True):
            model = replace(MODEL, name_frequency_adjustment=tf)
            full = predict_batch(SCOPE, ROWS, model, active)
            result = predict_union(SCOPE, ROWS, model, active, PAIRS)
            self.assertEqual(full.inputs, result.inputs)
            self.assertEqual(full.projection_sha256, result.projection_sha256)
            self.assertEqual(
                result,
                predict_union(SCOPE, ROWS[::-1], model, active, PAIRS[::-1]),
            )
            self.assertEqual(result.rule_counts, (*full.rule_counts, 2))
            extra, native, missing = result.pairs
            self.assertEqual((native,), full.pairs)
            self.assertEqual((extra.left.id, extra.right.id), (10, 20))
            self.assertEqual(extra.rule, "supplemental")
            self.assertEqual((missing.left.id, missing.right.id), (30, 50))
            self.assertEqual(missing.rule, "supplemental")
            self.assertAlmostEqual(missing.probability, model.prior)
            self.assertAlmostEqual(
                extra.weight,
                math.log2((0.01 / 0.99) * (0.1 / 0.96) * (0.2 / 0.95)),
            )

    def test_no_missing_native_edges_or_invalid_indices(self) -> None:
        for bad in (
            (),
            PAIRS[1:],
            PAIRS * 2,
            ((4, 0),),
            ((False, 4),),
            ((0, 5),),
            ((-1, 4),),
            ((1, 1),),
        ):
            with self.subTest(bad=bad), self.assertRaises(Refused):
                predict_union(SCOPE, ROWS, MODEL, active, bad)
        sparse = tuple(record(i, None, None) for i in range(257))
        with self.assertRaises(Refused):
            predict_union(SCOPE, sparse, MODEL, active, ())
        for roster in ((), sparse[:1], sparse[:2]):
            self.assertEqual(
                predict_union(SCOPE, roster, MODEL, active, ()).pairs, ()
            )

    def test_disallow_swaps_duplicates_and_partial_output(self) -> None:
        def score(i: int, j: int) -> dict[str, object]:
            return {
                "unique_id_l": i,
                "unique_id_r": j,
                "match_key": "5",
                "match_probability": 0.5,
                "match_weight": 0.0,
            }

        rows = (
            record(4, None, None),
            record(6, None, None),
            record(7, None, None),
        )
        for scores in (
            (),
            (score(0, 2),),
            (score(0, 1), score(0, 1)),
            (score(0, 1), score(1, 2)),
        ):
            with (
                patch("li_splink.union._score", return_value=scores),
                self.assertRaises(Refused),
            ):
                predict_union(SCOPE, rows, MODEL, active, ((0, 1),))

    def test_full_scope_fences_and_training_disjointness(self) -> None:
        with patch("li_splink.union.project") as project:
            with self.assertRaises(Refused):
                predict_union(SCOPE, ROWS, MODEL, lambda _: False, PAIRS)
            project.assert_not_called()
        checks = iter((True, False))
        with self.assertRaises(Refused):
            predict_union(SCOPE, ROWS, MODEL, lambda _: next(checks), PAIRS)
        model = estimate(
            replace(SCOPE, pin=b"T" * 32), TRAIN, MODEL, lambda _: True
        )
        with self.assertRaises(Refused):
            predict_union(SCOPE, ROWS, model, active, PAIRS)
        with self.assertRaises(Refused):
            predict_union(SCOPE, (TRAIN[0][0],), model, lambda _: True, ())

    def test_all_missing_is_neutral_and_all_five_passes_are_preserved(
        self,
    ) -> None:
        from itertools import combinations

        missing = (record(0, None, None), record(1, None, None))
        neutral = predict_union(SCOPE, missing, MODEL, active, ((0, 1),))
        self.assertAlmostEqual(neutral.pairs[0].probability, MODEL.prior)
        roster = tuple(
            record(i, name, code)
            for i, (name, code) in enumerate(
                (
                    ("alpha county", "A"),
                    ("alpha county", "B"),
                    ("alpha city", "C"),
                    ("bravo city", "D"),
                    ("bravo county hall", "E"),
                    ("delta", "A"),
                    (None, None),
                )
            )
        )
        full = predict_batch(SCOPE, roster, MODEL, active)
        self.assertTrue(all(full.rule_counts))
        result = predict_union(
            SCOPE,
            roster,
            MODEL,
            active,
            tuple(combinations(range(len(roster)), 2)),
        )
        self.assertEqual(full.rule_counts, result.rule_counts[:-1])
        self.assertEqual(
            full.pairs,
            tuple(p for p in result.pairs if p.rule != "supplemental"),
        )

    def test_expanded_study_is_separate_and_bounded(self) -> None:
        from li_splink.union import predict_panel

        sparse = tuple(record(i, None, None) for i in range(512))
        with self.assertRaises(Refused):
            predict_union(SCOPE, sparse, MODEL, active, ())
        with self.assertRaises(Refused):
            predict_panel(SCOPE, (*sparse, sparse[0]), MODEL, active, ())
        with self.assertRaises(Refused):
            predict_panel(SCOPE, sparse, MODEL, active, ((0, 1),) * 65537)
        result = predict_panel(SCOPE, sparse, MODEL, active, ((0, 511),))
        self.assertEqual(len(result.pairs), 1)
        self.assertNotEqual(
            result.profile,
            predict_union(SCOPE, ROWS, MODEL, active, PAIRS).profile,
        )
