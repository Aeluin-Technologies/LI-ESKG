"""I2 exhaustive posterior ceiling, support and paired control checks."""

import math
import unittest
from copy import deepcopy
from itertools import combinations

import numpy as np

from . import collision as study
from . import evaluation
from .independent import ARMS, SEED, panel
from .methods import solve
from .public import SPEC
from .test_learning import ROWS


class Collisions(unittest.TestCase):
    def test_exact_strict_ceiling_and_one_state_equality(self) -> None:
        for arm in ARMS:
            for n in range(2, 9):
                data = panel(arm, ROWS[:n], SEED)
                model = data["projection"]
                theta = n if arm == "mep" else 2
                a = study.concentration(model, theta)
                self.assertAlmostEqual(a, theta * 0.1)
                exact = solve(data | {"method": "exact"})
                self.assertLess(max(exact["probabilities"]), 1 / (1 + a))
                self.assertGreater(min(exact["complements"]), a / (1 + a))
                model["classes"] = [0]
                model["states"] = model["states"][:1]
                for s in model["scenarios"]:
                    s["prior"] = [1.0]
                self.assertEqual(study.concentration(model, theta), theta)
                exact = solve(data | {"method": "exact"})
                for k, v in (
                    ("probabilities", 1 / (1 + theta)),
                    ("complements", theta / (1 + theta)),
                ):
                    self.assertLess(max(abs(x - v) for x in exact[k]), 1e-10)

    def test_rare_state_and_scenario_remain_reachable(self) -> None:
        model = panel("dp", ROWS[:4], SEED)["projection"]
        a, b = model["scenarios"]
        a["weight"], b["weight"] = 1.0, 1e-20
        b["prior"] = [1e-30, 0.25, 0.25, 0.5]
        self.assertEqual(study.concentration(model, 2), 2e-30)
        lower = study.losses(0.5, 2e-30)
        self.assertEqual(lower["log_loss"], 1e-30)
        self.assertGreater(lower["brier"], 0)

    def test_prior_and_support_fail_closed(self) -> None:
        model = panel("dp", ROWS[:4], SEED)["projection"]
        for prior in (
            [0.5, 0.5],
            [1.0, 0.0, 0.0, 0.0],
            [0.25] * 3 + [math.nan],
            [0.25] * 3 + [True],
            [0.2] * 4,
        ):
            bad = deepcopy(model)
            bad["scenarios"][0]["prior"] = prior
            with self.assertRaises(ValueError):
                study.concentration(bad, 4)
        for key, value in (
            ("lambda_ppm", 250000),
            ("discount_ppm", 1),
            ("family", "ep-v1"),
        ):
            with self.assertRaises(ValueError):
                study.registered(SPEC | {"prior": SPEC["prior"] | {key: value}})
        with self.assertRaises(ValueError):
            study.check_grid(model)
        with self.assertRaises(ValueError):
            study.agree(
                {"brier": 0.25, "log_loss": 0.6}, {"brier": 0.25, "log_loss": 0.61}
            )

    def test_paired_contrast_against_direct_resampling(self) -> None:
        units = [0, 0, 1, 1, 2, 2]
        pairs = list(combinations(range(6), 2))
        y = np.array([units[i] == units[j] for i, j in pairs])
        splink = (np.full(15, 0.25), np.full(15, 0.75))
        floor = study.losses(float(y.mean()), 3.0)
        a = study.compare(units, pairs, y, splink, 3.0, 0)
        self.assertEqual(a["floor"], floor)
        direct = evaluation.bootstrap(
            units,
            pairs,
            y,
            {
                "oracle": (np.where(y, 0.25, 0.0), np.where(y, 0.75, 1.0)),
                "splink": splink,
            },
        )
        for m in (0.02, 0.05):
            delta = direct["oracle"] - (1 + m) * direct["splink"]
            for i, k in enumerate(study.METRICS):
                d = a["margins"][str(m)][k]
                self.assertAlmostEqual(d["point"], delta[0, i])
                self.assertEqual(d["valid"], 2000)
                np.testing.assert_allclose(
                    d["interval"],
                    np.quantile(delta[1:, i], [0.025, 0.975]),
                    rtol=0,
                    atol=1e-10,
                )
        self.assertEqual(study.exceeds(0.102, 0.1, 0.02), "boundary")
        self.assertEqual(study.exceeds(0.101, 0.1, 0.02), "not_excluded")
        self.assertEqual(study.exceeds(0.103, 0.1, 0.02), "excluded")
