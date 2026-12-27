"""Private whole-partition scoring boundary."""

import json
import math
import unittest

import licorne

from .test_fitted_copy import sample


def request(n: int = 4) -> dict:
    return sample() | {
        "strength": "unit",
        "partition": [i // 2 for i in range(n)],
        "orders": [list(range(n)), list(reversed(range(n)))],
        "rows": [[None, None]] * n,
    }


def score(data: dict) -> dict:
    raw = licorne.general_token_partition_v1(json.dumps(data))
    if len(raw.encode()) > 8192:
        raise AssertionError("excessive response")
    return json.loads(raw)


class WireTests(unittest.TestCase):
    def test_denial_and_shape(self):
        for tag in ("half", "unit", "three_halves", "double"):
            out = score(request(2) | {"strength": tag})
            self.assertEqual(
                set(out),
                {
                    "origin",
                    "abstain",
                    "publishable",
                    "strength",
                    "n",
                    "m",
                    "grid",
                    "linked",
                    "unlinked",
                    "bytes",
                    "work",
                    "log_root",
                },
            )
            self.assertEqual(out["origin"], "private_token_partition_v1")
            self.assertIs(out["abstain"], True)
            self.assertIs(out["publishable"], False)
            self.assertEqual(out["strength"], tag)
            self.assertEqual(
                (out["n"], out["m"], out["linked"], out["unlinked"]), (2, 2, 2, 2)
            )
            self.assertEqual(out["log_root"], 0)
            for cell, lam in zip(out["grid"], (0.25, 1, 4, 16), strict=True):
                self.assertEqual(
                    set(cell),
                    {"lambda", "log_reports", "log_minor", "partition_is_minor"},
                )
                self.assertEqual(cell["lambda"], lam)
                self.assertAlmostEqual(cell["log_reports"], 0.0)
                p = 1 / (1 + lam * 2)
                self.assertIs(cell["partition_is_minor"], p <= 0.5)
                self.assertAlmostEqual(cell["log_minor"], math.log(min(p, 1 - p)))
        with self.assertRaises(ValueError):
            licorne.general_token_strength_v1(json.dumps(request()))

    def test_extreme_neutral(self):
        data = request(512)
        data["training"] *= 128
        data["groups"] = [i // 2 for i in range(512)]
        data["design"] = "All"
        data["orders"] *= 50
        for one in (False, True):
            if one:
                data["partition"] = [0] * 512
            out = score(data)
            self.assertEqual((out["work"], out["bytes"]), (23957995520, 25354240))
            for cell in out["grid"]:
                theta = 512 * cell["lambda"]
                expected = math.fsum(
                    math.log((i if one else (1 if i % 2 else theta)) / (theta + i))
                    for i in range(1, 512)
                )
                self.assertTrue(cell["partition_is_minor"])
                self.assertLess(abs(cell["log_minor"] - expected), 1e-10)
            self.assertLess(out["grid"][-1]["log_minor"], -1400 if one else -2300)

    def test_strict_envelope(self):
        data = request()
        out = score(data)
        for key in ("bytes", "work"):
            self.assertEqual(score(data | {key: out[key]}), out)
        for change in (
            {"orders": []},
            {"orders": [[0, 1, 2, 3]] * 101},
            {"orders": [[0, 1, 2, 2]]},
            {"orders": [[0, 1, 2, 4]]},
            {"orders": [[0, True, 2, 3]]},
            {"orders": [[0, 1]]},
            {"partition": [0, 0, 2, 2]},
            {"partition": [0, 0, 1, True]},
            {"partition": [0, 0]},
            {"lambda": 1},
            {"strength": 1},
            {"strength": "triple"},
            {"truth": []},
            {"ratios": []},
            {"publishable": True},
            {"arm": "joint"},
            {"work": out["work"] - 1},
            {"bytes": out["bytes"] - 1},
            {"design": {"All": None}},
            {"design": {"Cross": [0, 0, 0, 0]}},
        ):
            with self.assertRaises(ValueError):
                score(data | change)
        for raw in (
            json.dumps(list(data.values())),
            json.dumps(data) + " " * 16777216,
            '{"orders":[],' + json.dumps(data)[1:],
        ):
            with self.assertRaises(ValueError):
                licorne.general_token_partition_v1(raw)
