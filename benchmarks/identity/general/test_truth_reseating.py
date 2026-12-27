"""T5 workload identity and empirical scoring checks outside timed runs."""

import json
import math
import unittest
from unittest.mock import patch

from . import truth_population as t4
from . import truth_reseating as t5
from . import truth_scale as t1


def fixture() -> dict:
    return {
        "origin": "set_trajectory_reseat_v1",
        "method": "trajectory_reseat",
        "abstain": True,
        "publishable": False,
        "known_at": 330,
        "work": 2345678,
        "bytes": 134217728,
        "scenario_count": 2,
        "worlds": [list(range(504))] * 4096,
        "masses": [1 / 4096] * 4096,
        "scenarios": [0] * 4096,
        "log_weights": [-1.0] * 4096,
        "probabilities": [0.005] * 16,
        "complements": [0.995] * 16,
        "max_gap": 0.0,
        "anchor": {
            "disagrees": [0.4, 0.6],
            "log_states": [-math.log(4.0)] * 4,
            "changed": [0.1, 0.9],
            "multiple": [0.2, 0.8],
            "membership": [[0.4, 0.6], [0.6, 0.4]],
            "observational_tie": False,
        },
    }


class Reseating(unittest.TestCase):
    def test_six_frozen_requests(self) -> None:
        for n in (504, 864, 4096):
            data, _ = t1.sample(n)
            for arm in ("mep", "dp"):
                request = t4.prepare(data, arm)
                self.assertEqual(t5.archived_input(request, n, arm), t5.ARCHIVE[n])
                with self.assertRaises(ValueError):
                    t5.archived_input(request, n, "mep" if arm == "dp" else "dp")
                with self.assertRaises(ValueError):
                    t5.archived_input(
                        request | {"budget": request["budget"] | {"seed": 0}}, n, arm
                    )
            data["rows"][0]["context"] = not data["rows"][0]["context"]
            with self.assertRaises(ValueError):
                t5.archived_input(t4.prepare(data, "dp"), n, "dp")

    def test_admit_actual_reservation_only(self) -> None:
        report = fixture()
        t5.validate_report(report, 504)
        t5.validate_report(report | {"work": 100_000_000_000, "bytes": 536870912}, 504)
        for key, value in (
            ("origin", "set_trajectory_v1"),
            ("method", "indexed_collapsed"),
            ("work", 100_000_000_001),
            ("work", 0),
            ("bytes", -1),
            ("bytes", True),
            ("bytes", 536870913),
            ("abstain", False),
            ("publishable", True),
            ("known_at", 329),
            ("scenario_count", 1),
            ("scenarios", [False] * 4096),
            ("masses", [1 / 4096 + 1e-14] * 4096),
            ("worlds", report["worlds"][:-1]),
            ("probabilities", [0.0] * 16),
            ("complements", [0.6] * 16),
            ("log_weights", [float("nan")] * 4096),
            ("max_gap", float("inf")),
        ):
            with self.assertRaises(ValueError):
                t5.validate_report(report | {key: value}, 504)

    def test_canonical_worlds_and_reconciliation(self) -> None:
        _, labels = t1.sample(504)
        report = fixture()
        summary = t5.evaluate(labels, report)
        self.assertEqual(summary["global"]["recall"], 0.0)
        self.assertIsNone(summary["global"]["precision"])
        self.assertEqual(len(summary["chains"]), 4)
        for bad in (True, 2):
            report["worlds"][0][0] = bad
            with self.assertRaises(ValueError):
                t5.evaluate(labels, report)

    def test_unattainable_conditional_estimate(self) -> None:
        report = fixture() | {"probabilities": [0.2] * 16, "complements": [0.8] * 16}
        with (
            patch.object(
                t5.licorne, "general_truth_reseat_v1", return_value=json.dumps(report)
            ),
            patch.object(t4, "_worker", return_value={"verified": False}),
            self.assertRaisesRegex(ArithmeticError, "conditional ceiling"),
        ):
            t5.run(504, "mep")

    def test_private_cli_schema_and_no_t4_rerun(self) -> None:
        with (
            patch.object(t5.licorne, "general_truth_v1", side_effect=AssertionError),
            patch.object(
                t5.licorne,
                "general_truth_reseat_v1",
                return_value=json.dumps(fixture()),
            ) as reseat,
            patch.object(t5, "usage", return_value={"max_rss_kib": 128}),
            patch.object(t4, "_worker", return_value={"verified": False}),
        ):
            result = json.loads(t5.envelope(t5.run(504, "mep")))
        self.assertEqual(reseat.call_count, 1)
        self.assertEqual(result["protocol"], "T5_reseating")
        self.assertEqual(result["input_sha256"], t5.ARCHIVE[504])
        self.assertEqual(result["reservation"], [2345678, 134217728])
        self.assertFalse(result["reference_pass"])
        self.assertFalse(result["eligible"])
        self.assertFalse(result["publication"])
        self.assertTrue(result["abstain"])
        self.assertEqual(result["diagnostics"]["status"], "indeterminate")
        self.assertFalse(
            {"worlds", "rows", "labels", "anchor", "masses", "projection"}.intersection(
                result
            )
        )
        with self.assertRaises(ValueError):
            t5.envelope({"test": "x" * (256 << 10)})
