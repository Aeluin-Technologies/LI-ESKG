"""Private admission, authority and deterministic accounting for X3."""

import json
import unittest
from itertools import combinations

import licorne

from .test_subset import request


def example() -> dict:
    r = request(4)
    return {k: r[k] for k in ("projection", "selection", "work", "bytes")} | {
        "draws": [[0, 1, 1, 0], [0, 0, 1, 1], [0, 1, 1, 0]],
        "queries": [[0, 1], [0, 2]],
    }


def invoke(x: dict) -> dict:
    return json.loads(licorne.general_pair_condition_v1(json.dumps(x)))


class PairCondition(unittest.TestCase):
    def test_exact_bounds_and_repetition(self):
        data = example()
        output = invoke(data)
        self.assertEqual(
            set(output), {"origin", "abstain", "publishable", "work", "bytes", "tails"}
        )
        self.assertEqual(output["origin"], "private_pair_condition_v1")
        self.assertIs(output["abstain"], True)
        self.assertIs(output["publishable"], False)
        self.assertEqual(len(output["tails"]), 6)
        self.assertEqual(output["tails"][:2], output["tails"][-2:])
        self.assertNotEqual(output["tails"][:2], output["tails"][2:4])
        for a, b in output["tails"]:
            self.assertTrue(min(a, b) > 0 and max(a, b) <= 1 and abs(a + b - 1) < 1e-10)
        data["work"] = 65536 + 128 * (16 + 3 * 3) * 5 * 5 * 4 + 128 * 9
        data["bytes"] = (
            1048576 + 64 * 16 * 5 + 128 * 4 * 5 * 5 + 32 * 3 * 5 + 128 * 6 + 4096 * 10
        )
        self.assertEqual(invoke(data), output)
        for k in ("work", "bytes"):
            with self.assertRaises(ValueError):
                invoke(data | {k: data[k] - 1})

    def test_closed_named_record(self):
        data = example()
        for raw in [
            json.dumps(list(data.values())),
            json.dumps(data)[:-1] + ',"draws":[]}',
            json.dumps(data | {"tag": "private-canary"}),
            " " * 16777216 + "{}",
        ]:
            with self.assertRaises(ValueError) as caught:
                licorne.general_pair_condition_v1(raw)
            self.assertNotIn("private-canary", str(caught.exception))
        for change in (
            {"draws": [[0, 2, 1, 2]]},
            {"draws": [[0, False, 1, 1]]},
            {"queries": [[0, 2], [0, 1]]},
            {"queries": [[0, 1]] * 2},
            {"bytes": 536870913},
            {"work": 10**12 + 1},
            {"projection": data["projection"] | {"log_mass": []}},
        ):
            with self.assertRaises(ValueError):
                invoke(data | change)

    def test_joint_ceilings(self):
        for n, d, q in [
            (12, 5000, 66),
            (864, 1158, 1),
            (864, 1157, 66),
            (865, 1, 1),
            (13, 1, 67),
        ]:
            data = example()
            p = data["projection"]
            p["observations"]["rows"] *= n // 4
            rows = p["observations"]["rows"]
            rows.extend(rows[: n % 4])
            if d == 1157:
                p["classes"] *= 16
                p["states"] *= 16
                for scenario in p["scenarios"]:
                    scenario["prior"] = [1 / 64] * 64
            data["draws"] = [[0] * n] * d
            data["queries"] = (
                list(combinations(range(13), 2))[:q]
                if n > 12
                else list(combinations(range(n), 2))[:q]
            )
            with self.assertRaises(ValueError):
                invoke(data)
