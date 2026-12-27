"""X3 keeps the original diagnostic veto and reports both sides."""

import unittest
from unittest.mock import patch

import numpy as np

from .pair_diagnostics import combine, contrast, screen


class Diagnostic(unittest.TestCase):
    def test_constant_half_and_threshold(self):
        x = np.random.default_rng(42).uniform(0.25, 0.75, (4, 256, 2))
        x[0, :128, 0] = 0.5 + np.arange(128) * 1e-14
        x[0, :, 1] += 0.20
        series = np.stack([x, 1 - x], axis=-1).reshape(-1, 2, 2)
        with patch(
            "general.pair_diagnostics.trace",
            return_value={"reason": None, "valid": True, "mcse": 0.001},
        ) as metric:
            result = screen(series, np.array([[0.01, 0.99], [0.02, 0.98]]))
        self.assertEqual(metric.call_count, 4)
        self.assertEqual(result["passed"], 0)
        for side in ("link", "separate"):
            self.assertEqual(result[side]["unresolved"], 1)
            self.assertEqual(result[side]["gap_failures"], 1)
            self.assertEqual(result[side]["defined"], 2)
            self.assertEqual(result[side]["over_twice"], 2)
            self.assertEqual(result[side]["passed_over_twice"], 0)
        self.assertEqual(combine([result, result])["pairs"], 4)

    def test_exact_constant_and_missing_truth(self):
        series = np.full((256, 1, 2), 0.5)
        record = screen(series, None)
        self.assertEqual(record["passed"], 0)
        self.assertEqual(record["link"]["constant"], 1)
        self.assertEqual(record["separate"]["defined"], 0)
        self.assertIsNone(record["link"]["over_twice"])
        for bad in (series[:-1], series * 0, series * np.nan, series * 2):
            with self.assertRaises(ValueError):
                screen(bad, None)

    def test_two_sided_success_and_mse_sign(self):
        values = np.linspace(0.2, 0.8, 64)
        x = np.tile(values, (4, 9, 1)).transpose(0, 2, 1)
        series = np.stack([x, 1 - x], axis=-1).reshape(-1, 9, 2)
        with patch(
            "general.pair_diagnostics.trace",
            return_value={"valid": True, "reason": None, "mcse": 0.001},
        ) as metric:
            stats = screen(series, np.tile([0.45, 0.55], (9, 1)))
        self.assertEqual(stats["passed"], 9)
        self.assertEqual(stats["link"]["passed_over_twice"], 9)
        self.assertEqual(
            sum(call.args[1] == 0.01 for call in metric.call_args_list), 16
        )
        counts = np.ones((2000, 3))
        result = contrast(np.array([-0.02, 1e-15, 0.01]), counts)
        self.assertEqual([result[k] for k in ("better", "tie", "worse")], [1, 1, 1])
        self.assertAlmostEqual(result["mean"], -0.01 / 3)
        self.assertEqual(result["valid"], 2000)
