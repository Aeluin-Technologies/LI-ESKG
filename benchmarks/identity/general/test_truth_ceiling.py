"""An analytic ceiling applies to exact pair probabilities under two registered priors."""

import unittest
from copy import deepcopy

from .methods import PRIORS
from .test_truth import run
from .truth_ceiling import bound
from .truth_oracle import mixed_input
from .truth_scale import sample


class CoassignmentCeiling(unittest.TestCase):
    def test_exact_mixed_support(self) -> None:
        for i in (0, 2):
            q = mixed_input()
            q["selection"] = {"profile": "custom_partition_model", "prior": PRIORS[i]}
            result = run(q)
            self.assertEqual(result["method"], "exact")
            model = bound(q["projection"], q["selection"])
            expected = min(min(s["prior"]) for s in result["reference"])
            self.assertAlmostEqual(model["minimum_mass"], expected, places=11)
            self.assertEqual(model["theta"], 1 if i == 0 else 8)
            self.assertLessEqual(
                max(result["probabilities"]), model["link_ceiling"] + 1e-10
            )

    def test_one_history_attains_the_bound(self) -> None:
        for i in (0, 2):
            q = mixed_input()
            q["selection"] = {"profile": "custom_partition_model", "prior": PRIORS[i]}
            p = q["projection"]
            p["states"] = p["states"][:1]
            p["classes"] = [0]
            for s in p["scenarios"]:
                s["prior"] = [1.0]
                s["features"] = []
            for row in p["rows"]:
                row["reports"] = [None, None]
            limit = bound(p, q["selection"])["link_ceiling"]
            self.assertAlmostEqual(limit, 1 / (2 if i == 0 else 9), places=11)
            self.assertLess(max(abs(v - limit) for v in run(q)["probabilities"]), 1e-10)

    def test_scale_membership_tilts(self) -> None:
        p, _ = sample(504)
        selection = {"profile": "custom_partition_model", "prior": PRIORS[2]}
        estimate = bound(p, selection)
        self.assertAlmostEqual(estimate["minimum_mass"], 0.19732471806894128, places=11)
        self.assertLess(estimate["link_ceiling"], 0.5)
        for i in (1, 3, 4):
            with self.assertRaises(ValueError):
                bound(p, selection | {"prior": PRIORS[i]})
        with self.assertRaises(ValueError):
            bound(p, selection | {"profile": "general_clustering"})
        for value in (0.0, -0.1, float("nan"), 1e20):
            changed = deepcopy(p)
            changed["scenarios"][0]["prior"][1] = value
            with self.assertRaises(ValueError):
                bound(changed, selection)
