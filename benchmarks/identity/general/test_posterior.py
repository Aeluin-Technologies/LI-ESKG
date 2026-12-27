"""Scientific qualification fails closed on unsupported traces and ties."""

import json
import unittest

import licorne
import numpy as np

from .methods import request
from .oracle import check
from .posterior import decide, diagnose, tails, trace


class Posterior(unittest.TestCase):
    def test_components(self) -> None:
        rng = np.random.default_rng(42)
        normal = rng.standard_normal((4, 1024))
        self.assertTrue(trace(normal)["valid"])
        normal[0] += 2
        self.assertFalse(trace(normal)["valid"])
        for p in (0.0, 0.5, 0.999):
            self.assertFalse(trace(rng.binomial(1, p, (4, 1024)))["valid"])
        normal[0] = 1.0
        self.assertFalse(trace(normal)["valid"])
        self.assertEqual(diagnose({}, [], 4, [], [])["status"], "indeterminate")

    def test_tie(self) -> None:
        run = {
            "worlds": [[0, 0], [0, 1]],
            "masses": [0.5, 0.5],
            "log_weights": [1.0, 1.0],
            "scenarios": [],
        }
        decisions = decide(run, "passed", 2.0, 1.0)
        self.assertTrue(all(not d["publication"] for d in decisions))
        self.assertTrue(all(d["abstain"] for d in decisions))
        self.assertIsNone(decisions[0]["labels"])
        self.assertTrue(decisions[0]["abstain"])
        self.assertEqual(decisions[2]["labels"], [0, 1])
        np.testing.assert_equal(tails(run, [(0, 1)]), ([0.5], [0.5]))

    def test_exact_oracle(self) -> None:
        result = check(4)
        self.assertLess(result["max_error"], 1e-10)

    def test_closed_wire(self) -> None:
        r = request(3)
        for override in (
            {"projection": None},
            {"bad": 0},
            {"method": "unknown"},
            {"queries": [[0, 1], [0, 1]]},
        ):
            with self.assertRaises(ValueError):
                licorne.general_infer(json.dumps(r | override))

    def test_decision_support_and_losses(self) -> None:
        run = {
            "worlds": [[0, 0, 1], [0, 0, 1], [0, 1, 2]],
            "masses": [1 / 3] * 3,
            "log_weights": [1.0, 1.0, 2.0],
            "scenarios": [0, 0, 0],
        }
        actions = decide(run, "indeterminate", 3.0, 1.0)
        self.assertTrue(all(d["abstain"] for d in actions))
        self.assertEqual(actions[0]["labels"], [0, 1, 2])
        self.assertAlmostEqual(actions[0]["risk"], 2 / 3)
        self.assertEqual(actions[1]["labels"], [0, 0, 1])
        self.assertAlmostEqual(actions[1]["risk"], 1 / 9)
        self.assertEqual(actions[2]["labels"], [0, 1, 2])
        self.assertAlmostEqual(actions[2]["risk"], 2 / 9)
        self.assertEqual(actions[4]["labels"], actions[2]["labels"])
        self.assertAlmostEqual(actions[3]["risk"], 2 * np.log(2) / (9 * np.log(3)))
        with self.assertRaises(ValueError):
            decide(run, "passed", 0.0, 1.0)
