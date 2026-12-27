"""Coverage endpoints, tiny off-grid dispersion and population risk controls."""

import unittest
from dataclasses import replace

import numpy as np

from . import continuous_rates as cr
from . import continuous_recovery as study


class ScoreTest(unittest.TestCase):
    def test_grid_interval(self):
        grid, _ = cr.fit(np.zeros((1, 2, 4, 4), dtype=int), cr.Audit(), oracle=True)
        for p, covered in ((0.01, [0, 1000]), (0.5, [1000, 1000]), (0.99, [1000, 0])):
            weights = np.broadcast_to([p, 1 - p], (1000, 2, 2))
            fit = replace(grid, weights=weights)
            report = study.summarize(fit, (0.25, 0.75), None)
            self.assertEqual(report["covered"], covered)
            self.assertIsNone(report["median"])
            self.assertFalse(report["screen"])
            outside = study.summarize(fit, (0.35, 0.65), None)
            self.assertEqual(outside["covered"], [1000 if p == 0.5 else 0] * 2)
            self.assertFalse(outside["specified"])
        tiny = np.ones((1000, 2, 2))
        tiny[:, :, 1] = np.linspace(1e-150, 1e-149, 1000)[:, None]
        report = study.summarize(replace(grid, weights=tiny), (0.35, 0.65), None)
        self.assertTrue(all(s > 0 for s in report["sample_sd"]))
        self.assertFalse(report["screen"])

    def test_empty_signal(self):
        brier, logloss = study.losses(cr.BACKGROUND, cr.BACKGROUND, cr.Audit())
        self.assertAlmostEqual(brier, 2 / 9)
        self.assertAlmostEqual(logloss, np.log(3) - 2 * np.log(2) / 3)
