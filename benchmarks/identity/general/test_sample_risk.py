"""X2 empirical risk oracle. Enumerate every action independently of Rust."""

import json
import sys
import unittest

import licorne
import numpy as np

from .subset import minimize
from .test_literal import partitions
from .test_subset import distance, risks


def compare(n: int) -> float:
    """Compare direct risks over a deterministic multiset, then repeat in reverse."""
    actions = np.asarray(list(partitions(n)))
    indices = np.random.default_rng(20270102 + n).integers(len(actions), size=103)
    indices = np.append(indices, indices[:16])
    draws = actions[indices].tolist()
    mass = np.bincount(indices, minlength=len(actions)) / len(indices)
    costs = risks(actions, mass)
    first, second = np.sort(costs, axis=0)[:2]
    error = 0.0
    for sample in (draws, draws[::-1] * 3):
        result = minimize(sample)
        error = max(
            error,
            distance(result["minimum"], first),
            distance(result["runner_up"], second),
        )
        for j, labels in enumerate(result["labels"]):
            expected = (
                None
                if second[j] - first[j] <= 1e-12
                else actions[np.argmin(costs[:, j])].tolist()
            )
            if labels != expected:
                raise ArithmeticError("wrong minimizer")
    return error


class EmpiricalTests(unittest.TestCase):
    def test_unobserved_and_zero_loss(self):
        draws = [[0, 0, 1], [0, 1, 0], [0, 1, 1]]
        choices = minimize(draws)
        self.assertEqual(choices["labels"][:2], [[0, 1, 2]] * 2)
        for draw in ([0, 0, 0, 0], [0, 1, 2, 3], [0, 1, 1, 0]):
            one = minimize([draw])
            self.assertEqual(one["labels"], [draw] * 3)
            self.assertEqual(one["minimum"], [0.0] * 3)

    def test_ties_and_cost_direction(self):
        sample = [[0, 0], [0, 1]]
        self.assertEqual(minimize(sample, 1000, 1000)["labels"], [None] * 3)
        self.assertEqual(minimize(sample, 0.001, 1000)["labels"], [None, [0, 0], None])
        self.assertEqual(minimize(sample, 1000, 0.001)["labels"], [None, [0, 1], None])

    def test_closed_wire(self):
        valid = {
            "draws": [[0, 1]],
            "merge_cost": 1,
            "split_cost": 1,
            "work": 10**12,
            "bytes": 536870912,
        }
        for change in (
            {"weights": [1]},
            {"publishable": True},
            {"work": 10**12 + 1},
            {"bytes": 536870913},
            {"bytes": 1},
            {"work": 1},
            {"draws": [[0, 2]]},
            {"draws": [[0, True]]},
            {"draws": [[0, -1]]},
            {"draws": []},
            {"draws": [[0, 1]] * 8193},
        ):
            with self.assertRaises(ValueError):
                licorne.general_sample_risk_v1(json.dumps(valid | change))
        with self.assertRaises(ValueError):
            licorne.general_sample_risk_v1('{"work":1,' + json.dumps(valid)[1:])


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private X2 oracle failed", file=sys.stderr)
    errors = [compare(i) for i in range(2, 9)]
    print(
        json.dumps(
            {
                "protocol": "X2",
                "cases": len(errors),
                "draws": 119,
                "replicated": 357,
                "max_error": max(errors),
                "publication": False,
                "eligible": False,
                "abstain": True,
            },
            allow_nan=False,
        )
    )
