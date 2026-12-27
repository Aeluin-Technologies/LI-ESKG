"""T3 checks outside the timed 1,000-panel experiment."""

import json
import math
import unittest
from copy import deepcopy
from unittest.mock import patch

import licorne

from . import truth_transfer as t3


class Transfer(unittest.TestCase):
    def test_isolation_replay_and_measurement_design(self) -> None:
        case = t3.generate(9)
        self.assertTrue(case == t3.generate(9), "generator replay")
        self.assertTrue(case != t3.generate(10), "independent streams")
        with self.assertRaises(ValueError):
            t3.generate(1000)
        self.assertTrue(case.audit_keys.isdisjoint(case.test_keys))
        self.assertEqual(len(case.audit_keys), 128)
        self.assertTrue(all(x[2] in (0, 1) and x[3] < 10 for x in case.audit_keys))
        self.assertTrue(all(x[2] in (2, 3) and x[3] >= 10 for x in case.test_keys))
        before, after = t3.requests(case.rows, (0.3, 0.7))
        self.assertEqual(len(before["queries"]), 15)
        self.assertEqual(before["anchor"], {"row": 5, "field": 0, "earlier": 10})
        for row in before["projection"]["rows"]:
            self.assertEqual(
                set(row),
                {
                    "source",
                    "valid_at",
                    "observed_at",
                    "recorded_at",
                    "context",
                    "reports",
                },
            )
        self.assertEqual(
            [x["weight"] for x in after["projection"]["scenarios"]], [0.3, 0.7]
        )
        for x in after["projection"]["scenarios"]:
            x["weight"] = 0.5
        self.assertTrue(before == after, "paired input mismatch")
        forged = deepcopy(case.rows)
        forged[0]["label"] = 0
        with self.assertRaises(ValueError):
            t3.requests(forged, (0.5, 0.5))

    def test_audit_no_information_and_verified_denominators(self) -> None:
        design = t3.generate(0).audit
        weights, error, count = t3.calibrate(design)
        self.assertLessEqual(count, 256)
        self.assertLess(error, 1e-10)
        self.assertAlmostEqual(sum(weights), 1.0)
        for record in design["group"]:
            record["evidence"] = {"kind": "reports_only"}
        self.assertEqual(t3.calibrate(design)[0], (0.5, 0.5))
        design["group"][0]["evidence"] = {
            "kind": "audited",
            "members": 2,
            "detected": 0,
            "omitted": 0,
            "nonmembers": 3,
            "rejected": 0,
            "introduced": 0,
        }
        self.assertEqual(t3.calibrate(design)[2], 5)
        design["group"][0]["evidence"]["omitted"] = 1
        with self.assertRaises(ValueError):
            t3.calibrate(design)

    def test_wire_rejects_positional_fields_and_secrets(self) -> None:
        design = t3.generate(0).audit
        raw = json.dumps(design)
        for trail in (
            (),
            ("prior", 0),
            ("prior", 0, "stages", 0),
            ("group", 0),
            ("group", 0, "evidence"),
        ):
            invalid = deepcopy(design)
            cursor = invalid
            for key in trail[:-1]:
                cursor = cursor[key]
            if trail:
                cursor[trail[-1]] = list(cursor[trail[-1]].values())
            else:
                invalid = list(cursor.values())
            with self.assertRaises(ValueError):
                licorne.general_truth_calibrate_v1(json.dumps(invalid))
        for bad in (
            raw + " " * 16384,
            raw.replace('"weight":', '"weight":0.5,"weight":', 1),
            json.dumps(design | {"labels": []}),
            json.dumps(design | {"authority": True}),
        ):
            with self.assertRaises(ValueError):
                licorne.general_truth_calibrate_v1(bad)
        design["group"][0]["evidence"] = {"kind": "reports_only", "members": None}
        with self.assertRaises(ValueError):
            licorne.general_truth_calibrate_v1(json.dumps(design))
        with (
            patch.object(
                licorne, "general_truth_calibrate_v1", return_value=" " * 16385
            ),
            self.assertRaises(ValueError),
        ):
            t3.calibrate(t3.generate(0).audit)

    def test_missing_and_empty_observed_anchor(self) -> None:
        case = t3.generate(1)
        for checked in (None, []):
            rows = deepcopy(case.rows)
            rows[5]["reports"][0] = checked
            req = t3.requests(rows, (0.8, 0.2))[1]
            errors = {}
            response = t3.solve(req, errors)
            self.assertLess(max(errors.values()), 1e-10)
            status = response["anchor"]["disagrees"]
            if checked is None:
                self.assertIsNone(status)
            else:
                self.assertEqual(status, [1.0, 0.0])

    def test_paired_statistics_and_structural_zeros(self) -> None:
        finite = t3.score([True, False], [(0.9, 0.1), (0.2, 0.8)])
        self.assertAlmostEqual(finite.brier, 0.025)
        contrary = t3.score([True], [(0.0, 1.0)])
        self.assertEqual(contrary.impossible, 1)
        self.assertTrue(math.isinf(contrary.loss))
        self.assertIsNone(t3.statistics([1.0, 1.0])["ci95"])
        self.assertIsNone(t3.statistics([1.0, math.inf])["ci95"])
        self.assertIsNotNone(t3.statistics([0.0, 1.0])["ci95"])
        with self.assertRaises(ValueError):
            t3.score([True], [(0.9, 0.2)])
        with self.assertRaises(ValueError):
            t3.score([], [])

    def test_closed_calibration_response(self) -> None:
        design = t3.generate(5).audit
        original = json.loads(licorne.general_truth_calibrate_v1(json.dumps(design)))
        malformed = deepcopy(original)
        malformed["strata"][0][0]["trials"] += 1
        for invalid in (
            original | {"origin": "unverified"},
            original | {"publishable": True},
            original | {"abstain": False},
            original | {"weights": [0.5, 0.4]},
            original | {"unexpected": None},
            malformed,
        ):
            with (
                patch.object(
                    licorne,
                    "general_truth_calibrate_v1",
                    return_value=json.dumps(invalid),
                ),
                self.assertRaises(ValueError),
            ):
                t3.calibrate(design)
