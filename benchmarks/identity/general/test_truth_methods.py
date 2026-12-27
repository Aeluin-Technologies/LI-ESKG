"""Small-sample calibration of a shared scenario with finite trajectories."""

import json
import math
import unittest
from itertools import combinations

from .truth_methods import compare


def neutral(n: int) -> dict:
    return {
        "weight": 1.0,
        "prior": [0.2, 0.3, 0.5],
        "log_mass": [[-1000000.0] * 3 for _ in range(n)],
    }


class TruthMethods(unittest.TestCase):
    def test_constant_channel_recovers_prior_and_every_kernel(self) -> None:
        output = compare([neutral(8)], list(combinations(range(8), 2)), 315)
        self.assertFalse(output["publication"])
        self.assertTrue(output["abstain"])
        rows = output["methods"]
        self.assertEqual(rows["exact"]["partitions"], 4140)
        self.assertAlmostEqual(rows["exact"]["mean_pair_probability"], 1 / 9, places=11)
        self.assertLess(rows["rust_exact"]["max_pair_error"], 1e-10)
        self.assertLess(rows["structured_vi"]["joint_tv"], 1e-10)
        self.assertLess(rows["structured_vi"]["elbo_gap"], 1e-10)
        self.assertLess(rows["smc"]["max_pair_error"], 0.1)
        self.assertEqual(rows["smc"]["resampling_steps"], 7)
        for key in ("collapsed", "partial", "uniform_split"):
            self.assertLess(rows[key]["max_pair_error"], 0.08)
            self.assertEqual(rows[key]["diagnostics"]["status"], "indeterminate")
        encoded = json.dumps(output, allow_nan=False)
        for key in ("worlds", "log_mass", "labels", "queries"):
            self.assertNotIn('"' + key + '":', encoded)

    def test_global_scenario_not_an_independent_redraw_per_block(self) -> None:
        x = (0.95, 0.25, 0.60)
        y = (0.10, 0.65, 0.25)
        z = (0.90, 0.20, 0.11)
        cases = [
            {
                "weight": 0.5,
                "prior": [1 / 3] * 3,
                "log_mass": [list(map(math.log, row)) for row in block],
            }
            for block in ((x, x), (y, z))
        ]
        # For theta=2, the prior has twice as much mass on separation.
        joined = sum((a * a + b * c) / 6 for a, b, c in zip(x, y, z, strict=True))
        split = (sum(x) ** 2 + sum(y) * sum(z)) / 18
        rows = compare(cases, [(0, 1)], 1024)["methods"]
        self.assertAlmostEqual(
            rows["exact"]["mean_pair_probability"],
            joined / (joined + 2 * split),
            places=11,
        )
        self.assertLess(rows["rust_exact"]["max_pair_error"], 1e-10)
        self.assertGreater(rows["structured_vi"]["elbo_gap"], 1e-4)
        self.assertGreater(rows["structured_vi"]["joint_tv"], 1e-3)
        self.assertLess(rows["smc"]["max_scenario_error"], 0.1)
        self.assertLess(rows["smc"]["joint_tv"], 0.1)

    def test_refuse_ambiguous_or_unbounded_inputs(self) -> None:
        case = neutral(2)
        for patch in (
            {"prior": [0.1, 0.2, 0.3]},
            {"prior": [0.5, 0.5]},
            {"weight": 0.99},
            {"log_mass": [[0.0, 0.0, 0.0], [0.0, 0.0, math.nan]]},
            {"extra": 1},
        ):
            with self.assertRaises(ValueError):
                compare([case | patch], [(0, 1)], 0)
        for data, pairs in (
            ([], [(0, 1)]),
            ([neutral(9)], [(0, 1)]),
            ([case], []),
            ([case], [(0, 0)]),
            ([case], [(0, 1), (0, 1)]),
        ):
            with self.assertRaises(ValueError):
                compare(data, pairs, 0)
