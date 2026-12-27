"""Small synthetic contracts against the pinned Splink distribution."""

import unittest
from dataclasses import dataclass, replace
from unittest.mock import patch

import duckdb
from splink import DuckDBAPI, block_on
from splink.blocking_analysis import count_comparisons_from_blocking_rules

from li_splink import Calibration, Field, Record, Refused, Scope, predict
from li_splink.adapter import register_projection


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
            "match_key": "1",
            "match_probability": 0.5,
            "match_weight": 0.0,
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
                            {"unique_id_l": 1, "unique_id_r": 3}
                            if issue
                            else {}
                        )
                        | issue,
                    ],
                ),
                self.assertRaisesRegex(Refused, "prediction"),
            ):
                predict(SCOPE, ROWS, MODEL, active)

    def test_returned_rule_must_be_first_nonmissing_agreement(self) -> None:
        for i, j, rule in ((0, 1, "0"), (0, 3, "1"), (1, 2, "1"), (2, 3, "0")):
            row = {
                "unique_id_l": i,
                "unique_id_r": j,
                "match_key": rule,
                "match_probability": 0.5,
                "match_weight": 0.0,
            }
            with (
                self.subTest(i=i, j=j, rule=rule),
                patch("li_splink.adapter._predictions", return_value=[row]),
                self.assertRaisesRegex(Refused, "prediction"),
            ):
                predict(SCOPE, ROWS, MODEL, active)
        missing = (record(1, None, None), record(2, "", " "))
        with (
            patch(
                "li_splink.adapter._predictions",
                return_value=[
                    {
                        "unique_id_l": 0,
                        "unique_id_r": 1,
                        "match_key": "0",
                        "match_probability": 0.5,
                        "match_weight": 0.0,
                    }
                ],
            ),
            self.assertRaisesRegex(Refused, "prediction"),
        ):
            predict(SCOPE, missing, MODEL, active)

    def test_missing_predictions_refuse_the_whole_projection(self) -> None:
        # In sorted order 0-3 agrees on both fields and 0-1 and 1-3 on
        # postcode. All individual scores below are internally consistent.
        rows = [
            {
                "unique_id_l": left,
                "unique_id_r": right,
                "match_key": rule,
                "match_probability": 0.5,
                "match_weight": 0.0,
            }
            for left, right, rule in ((0, 3, "0"), (0, 1, "1"), (1, 3, "1"))
        ]
        for truncated in ([], rows[1:], rows[:1], rows[:-1]):
            with (
                self.subTest(count=len(truncated)),
                patch("li_splink.adapter._predictions", return_value=truncated),
                self.assertRaisesRegex(Refused, "incomplete"),
            ):
                predict(SCOPE, ROWS, MODEL, active)

    def test_exact_native_counts_with_nulls_and_overlapping_rules(self) -> None:
        # All cells of the agreement table, including SQL NULL in either
        # field, are repeated. The provider alone generates the pairs.
        grid = tuple(
            (a, b)
            for a in (None, "ab", "é", "e\u0301")
            for b in (None, "c", "bc")
        )
        for copies, expected_pairs in ((1, 21), (2, 95), (4, 402)):
            fields = grid * copies
            records = tuple(record(i, a, b) for i, (a, b) in enumerate(fields))
            result = predict(SCOPE, records, MODEL, active)
            with duckdb.connect(
                ":memory:",
                config={"threads": 1, "enable_external_access": "false"},
            ) as db:
                db.execute(
                    "CREATE TABLE projected (unique_id BIGINT, nm VARCHAR, "
                    "pc VARCHAR)"
                )
                db.executemany(
                    "INSERT INTO projected VALUES (?, ?, ?)",
                    [(i, a, b) for i, (a, b) in enumerate(fields)],
                )
                name, code = count_comparisons_from_blocking_rules(
                    register_projection(DuckDBAPI(db)),
                    blocking_rules=[block_on("nm"), block_on("pc")],
                    link_type="dedupe_only",
                    record_sample_proportion=1.0,
                )
            self.assertFalse(name["is_estimate"] or code["is_estimate"])
            self.assertEqual(len(result.pairs), expected_pairs)
            self.assertEqual(
                len(result.pairs), code["cumulative_comparison_count"]
            )
            for expected, column in ((name, "name"), (code, "postcode")):
                self.assertEqual(
                    sum(pair.rule == column for pair in result.pairs),
                    expected["marginal_comparison_count"],
                )

    def test_log2_odds_validate_both_tails_without_overflow(self) -> None:
        # Keep exactly one expected candidate for this single-row fixture.
        records = (record(1, "alpha", "A"), record(2, "beta", "A"))
        for probability, weight, valid in (
            (0.9, -3.0, False),
            (0.5 + 1e-10, 0.0, False),
            (0.5 + 1e-16, 0.0, True),
            (0.0, -100.0, False),
            (1.0, 50.0, False),
            (2.0**-100, -100.0, True),
            (2.0**-99, -100.0, False),
            (2.0**-1074, -1074.0, True),
            (0.0, -2000.0, True),
            (1.0, 2000.0, True),
            (0.0, 2000.0, False),
            (1.0, -2000.0, False),
        ):
            row = {
                "unique_id_l": 0,
                "unique_id_r": 1,
                "match_key": "1",
                "match_probability": probability,
                "match_weight": weight,
            }
            with (
                self.subTest(p=probability, w=weight),
                patch("li_splink.adapter._predictions", return_value=[row]),
            ):
                if valid:
                    result = predict(SCOPE, records, MODEL, active)
                    self.assertEqual(result.pairs[0].probability, probability)
                else:
                    with self.assertRaisesRegex(Refused, "prediction"):
                        predict(SCOPE, records, MODEL, active)
