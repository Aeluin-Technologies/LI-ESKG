"""Private K1 wire and admission tests."""

import json
import math
import unittest

import licorne

from .public import SPEC


def request():
    return {
        "selection": SPEC,
        "rate": "integrated",
        "training": [0, 0],
        "labels": [0, 1],
        "observed": [1, 1],
        "masses": [0.6, 0.2],
        "work": 10**10,
        "bytes": 1 << 28,
    }


def call(data):
    return json.loads(licorne.general_key_v1(json.dumps(data)))


class KeyTest(unittest.TestCase):
    def test_two_rows(self):
        result = call(request())
        self.assertEqual(result["origin"], "private_key_v1")
        self.assertFalse(result["publishable"])
        self.assertTrue(result["abstain"])
        self.assertEqual(result["groups"], [0, 0])
        self.assertEqual(len(result["tails"]), 1)
        i, j, p, q = result["tails"][0]
        self.assertEqual((i, j), (0, 0))
        # P(same)=1/3 and the integrated likelihood ratio for sameness is 1+4/3.
        self.assertAlmostEqual(p, 7 / 13, places=13)
        self.assertAlmostEqual(q, 6 / 13, places=13)
        self.assertAlmostEqual(result["prediction"][0], math.log(13 / 9), places=13)

    def test_no_hidden_selection_or_authority(self):
        for change in (
            {"rate": "test"},
            {"labels": [1, 0]},
            {"training": [0, 2]},
            {"observed": [0]},
            {"observed": [0] * 513},
            {"observed": [1, 2]},
            {"masses": [1, 1]},
            {"masses": [0.3, 1e-201]},
            {"masses": [0.2, 0.3, 0.1]},
            {"masses": [0.1, float("nan")]},
            {"work": 0},
            {"bytes": 0},
            {"selection": SPEC | {"profile": "general_clustering"}},
            {"held": [0, 1]},
            {"eligible": True},
        ):
            with self.assertRaises(ValueError):
                call(request() | change)

    def test_rare_and_reservations(self):
        data = request() | {"masses": [0.7, 1e-190], "rate": "fixed"}
        x = call(data)
        self.assertEqual(x["tails"][0][2], 1.0)
        # RR mass 1/4, full separation mass 2/3. Ratio tends to 8 q.
        self.assertLess(abs(math.log(x["tails"][0][3]) - math.log(8e-190)), 1e-10)
        charge = {k: x[k] for k in ("work", "bytes")}
        self.assertEqual(x, call(data | charge))
        for k, v in charge.items():
            with self.assertRaises(ValueError):
                call(data | {k: v - 1})
