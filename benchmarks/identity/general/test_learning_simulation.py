"""Design checks for the prospective U1 calibration simulation."""

import unittest
from itertools import combinations

import numpy as np

from . import learning as u
from .learning_design import WEIGHTS


class Simulation(unittest.TestCase):
    def test_paired_review_and_disjoint_streams(self):
        for index in range(10):
            draw = u.experiment(index)
            self.assertEqual(draw, u.experiment(index))
            self.assertNotEqual(draw, u.experiment(index + 1))
            self.assertEqual(len(draw.training), 48)
            self.assertEqual(len(draw.prediction), 6)
            self.assertEqual(len(draw.gold), 15)
            self.assertEqual(
                set(draw.designs), {"unlabelled", "noisy", "verified", "complete"}
            )
            for bare, weak, one, all_pairs in zip(
                *(
                    draw.designs[k]
                    for k in ("unlabelled", "noisy", "verified", "complete")
                ),
                strict=True,
            ):
                self.assertEqual(bare["reviews"], [])
                self.assertEqual(len(one["reviews"]), 1)
                self.assertEqual(len(weak["reviews"]), 1)
                self.assertEqual(len(all_pairs["reviews"]), 6)
                self.assertIn(one["reviews"][0], all_pairs["reviews"])
                self.assertEqual(
                    [(r["left"], r["right"]) for r in all_pairs["reviews"]],
                    list(combinations(range(4), 2)),
                )
                for k in ("left", "right"):
                    self.assertEqual(one["reviews"][0][k], weak["reviews"][0][k])
                self.assertEqual(weak["reviews"][0]["sensitivity_ppm"], 850000)
                self.assertEqual(weak["reviews"][0]["false_positive_ppm"], 150000)
        for index in (-1, 1000):
            with self.assertRaises(ValueError):
                u.experiment(index)

    def test_complete_cutoff_ties_and_losses(self):
        for truth in range(4):
            scores = u.parameter(np.array([0.92, 0.03, 0.03, 0.02]), truth)
            self.assertAlmostEqual(scores["set_mass"], 0.98)
            self.assertEqual(scores["included"], truth != 3)
            self.assertAlmostEqual(
                scores["brier"],
                0.92**2 + 0.03**2 * 2 + 0.02**2 + 1 - 2 * scores["true_mass"],
            )
        self.assertAlmostEqual(u.parameter(np.array(WEIGHTS), 0)["set_mass"], 1)
        for bad in (
            [0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5, float("nan"), 0.1],
        ):
            with self.assertRaises(ValueError):
                u.parameter(np.array(bad), 3)

    def test_common_resamples(self):
        draws = np.array([[0.2, 0.3, 0.1, 0.4], [0.1, 0.9, 0.8, 0.2]])
        intervals = u.contrasts({"unlabelled": draws, "test": draws + 0.05})
        for result in intervals["test"].values():
            self.assertAlmostEqual(result["difference"], 0.05)
            np.testing.assert_allclose(result["interval"], [0.05, 0.05])
