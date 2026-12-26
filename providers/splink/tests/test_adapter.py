"""Small synthetic contracts against the pinned Splink distribution."""

import unittest
from dataclasses import dataclass, replace
from unittest.mock import patch

from li_splink import Calibration, Field, Record, Refused, Scope, predict


@dataclass(frozen=True)
class Observation:
    id: int
    source: int
    content_hash: bytes


@dataclass(frozen=True)
class Context:
    host_snapshot: int
    candidate_snapshot: int


def record(i: int, name: str | None, postcode: str | None) -> Record:
    return Record(Observation(i, 7, bytes([i % 256]) * 32), name, postcode)


SCOPE = Scope.capture(b"S" * 32, Context(3, 5))
MODEL = Calibration(11, 12, 13, 0.1, Field(0.9, 0.1), Field(0.8, 0.2))
ROWS = (
    record(2**64 - 1, "alpha", "A"),
    record(7, "alpha", "A"),
    record(9, "beta", "A"),
    record(13, None, None),
)


def active(scope: Scope) -> bool:
    return scope == SCOPE


class Adapter(unittest.TestCase):
    def test_native_union_is_unthresholded_and_stable(self) -> None:
        result = predict(SCOPE, ROWS, MODEL, active)
        self.assertEqual(result, predict(SCOPE, ROWS[::-1], MODEL, active))
        self.assertEqual(len(result.pairs), 3)
        scores = {(p.left.id, p.right.id): p for p in result.pairs}
        both = scores[7, 2**64 - 1]
        self.assertEqual(both.left.source, 7)
        self.assertEqual(both.left.content_hash, bytes([7]) * 32)
        self.assertEqual(both.rule, "name")
        self.assertAlmostEqual(both.probability, 0.8)
        weak = scores[7, 9]
        self.assertEqual(weak.rule, "postcode")
        self.assertAlmostEqual(weak.probability, 4 / 85)
        self.assertEqual(result.model, MODEL)
        self.assertEqual(result.scope, SCOPE)
        self.assertEqual(len(result.inputs), 4)
        self.assertNotIn("alpha", repr(result))

    def test_missing_and_empty_support(self) -> None:
        partial = (record(7, "x", None), record(9, "x", "A"))
        result = predict(SCOPE, partial, MODEL, active)
        self.assertAlmostEqual(result.pairs[0].probability, 0.5)
        for group in (
            (),
            ROWS[:1],
            (record(1, None, ""), record(2, " ", None)),
        ):
            self.assertEqual(predict(SCOPE, group, MODEL, active).pairs, ())

    def test_duplicate_identity_and_conflicting_sources_refuse(self) -> None:
        for conflict in (
            ROWS[0],
            Record(Observation(2**64 - 1, 8, b"x" * 32), "other", None),
        ):
            with self.assertRaises(Refused):
                predict(SCOPE, (*ROWS, conflict), MODEL, active)

    def test_authorization_and_invalid_parameters_fail_closed(self) -> None:
        with self.assertRaises(Refused):
            predict(SCOPE, ROWS, MODEL, lambda _: False)
        checks = iter([True, False])
        with self.assertRaises(Refused):
            predict(SCOPE, ROWS, MODEL, lambda _: next(checks))
        for value in (0.0, float("nan"), 1.0):
            with self.assertRaises(Refused):
                predict(SCOPE, ROWS, replace(MODEL, prior=value), active)

    def test_native_failure_is_private(self) -> None:
        with patch(
            "li_splink.adapter.Linker", side_effect=RuntimeError("alpha")
        ):
            with self.assertRaises(Refused) as failure:
                predict(SCOPE, ROWS, MODEL, active)
        self.assertNotIn("alpha", str(failure.exception))
        self.assertIsNone(failure.exception.__context__)

    def test_frequency_uses_current_projection_only(self) -> None:
        model = replace(MODEL, name_frequency_adjustment=True)
        a, b = record(1, "a", None), record(2, "a", None)
        first = predict(SCOPE, (a, b), model, active)
        larger = predict(SCOPE, (a, b, record(3, "other", None)), model, active)
        self.assertNotEqual(first.projection_sha256, larger.projection_sha256)
        self.assertLess(first.pairs[0].probability, larger.pairs[0].probability)
        self.assertEqual(first, predict(SCOPE, (a, b), model, active))

    def test_external_refusal_cannot_leak_diagnostics(self) -> None:
        def rejected(_: Scope) -> bool:
            raise Refused("private")

        with self.assertRaises(Refused) as failure:
            predict(SCOPE, ROWS, MODEL, rejected)
        self.assertNotIn("private", str(failure.exception))

    def test_bad_output_and_budgets_are_atomic(self) -> None:
        for records in ((record(3, "a" * 513, None),), ROWS * 65):
            with self.assertRaises(Refused):
                predict(SCOPE, records, MODEL, active)
        good = {
            "unique_id_l": 0,
            "unique_id_r": 1,
            "match_key": "0",
            "match_probability": 0.9,
            "match_weight": 3.169925,
        }
        for issue in (
            {},
            {"unique_id_r": -1},
            {"unique_id_r": 4},
            {"match_probability": float("nan")},
            {"match_key": "2"},
            {"match_weight": float("inf")},
        ):
            with (
                patch(
                    "li_splink.adapter._predictions",
                    return_value=[
                        good,
                        good
                        | (
                            {"unique_id_l": 1, "unique_id_r": 2}
                            if issue
                            else {}
                        )
                        | issue,
                    ],
                ),
                self.assertRaises(Refused),
            ):
                predict(SCOPE, ROWS, MODEL, active)
