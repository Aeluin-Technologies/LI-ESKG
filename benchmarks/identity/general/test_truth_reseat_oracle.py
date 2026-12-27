"""T5 deterministic controls, independent of the two measured Rust runs."""

import unittest
from copy import deepcopy

import numpy as np

from . import truth_reseat_oracle as t5
from .truth_oracle import law, mixed_input


class ReseatingIdentity(unittest.TestCase):
    def test_uninformative_assignments_restore_both_priors(self) -> None:
        data = mixed_input()
        scenarios = list(law(data["projection"]))
        for case in scenarios:
            case["log_mass"] = np.full((8, 4), -2.0)
        for theta in (1.0, 8.0):
            result = t5.assignments(scenarios, theta)
            self.assertAlmostEqual(result.log_evidence, -16.0, places=10)
            np.testing.assert_allclose(
                result.pairs[0], 1 / (1 + theta), rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                result.pairs[1], theta / (1 + theta), rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                result.scenarios, [s["weight"] for s in scenarios], rtol=0, atol=1e-10
            )
            expected = sum(s["weight"] * s["prior"] for s in scenarios)
            np.testing.assert_allclose(result.history, expected, rtol=0, atol=1e-10)

    def test_assignment_and_partition_sums(self) -> None:
        data = mixed_input()
        cases = list(law(data["projection"]))
        for theta in (1.0, 8.0):
            exact = t5.assignments(cases, theta)
            _, _, _, point = t5.enumeration(cases, theta)
            np.testing.assert_allclose(point.pairs, exact.pairs, rtol=0, atol=1e-10)
            np.testing.assert_allclose(point.history, exact.history, rtol=0, atol=1e-10)
            self.assertAlmostEqual(point.log_evidence, exact.log_evidence, places=10)

    def test_shape_and_normalization_refusals(self) -> None:
        cases = list(law(mixed_input()["projection"]))
        invalid = deepcopy(cases)
        invalid[0]["prior"][0] = 0.6
        for bad in (cases[:1], invalid, cases * 3):
            with self.assertRaises(ValueError):
                t5.assignments(bad, 8.0)
        for theta in (0.0, 2.0, True, float("nan")):
            with self.assertRaises(ValueError):
                t5.assignments(cases, theta)

    def test_sample_schedule_refusals(self) -> None:
        data = mixed_input()
        synthetic = {
            "origin": "set_trajectory_reseat_v1",
            "method": "trajectory_reseat",
            "abstain": True,
            "publishable": False,
            "known_at": 31,
            "scenario_count": 2,
            "work": 1024,
            "bytes": 4096,
            "log_evidence": None,
            "worlds": [[0] * 8] * 4096,
            "masses": [1 / 4096] * 4096,
            "log_weights": [1.0] * 4096,
            "scenarios": [0] * 4096,
            "max_gap": 0.0,
            "probabilities": [0.2] * 28,
            "complements": [0.8] * 28,
        }
        t5._validate(synthetic, data, True)
        for override in (
            {"known_at": 30},
            {"origin": "set_trajectory_v1"},
            {"method": "exact"},
            {"work": 0},
            {"bytes": 536870913},
            {"abstain": False},
            {"masses": [1 / 4096 + 1e-14] * 4096},
            {"log_evidence": 0.0},
            {"scenarios": [False] * 4096},
            {"worlds": [[1] * 8] * 4096},
            {"worlds": [[False] * 8] * 4096},
            {"log_weights": [1.0] * 4095},
            {"complements": [0.7] * 28},
        ):
            with self.assertRaises(ValueError):
                t5._validate(synthetic | override, data, True)
