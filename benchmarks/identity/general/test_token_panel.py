"""F2 must fail closed on mismatched controls and preserve paired contrasts."""

import unittest

import numpy as np

from . import token_panel as panel


class PanelTests(unittest.TestCase):
    def test_comparison(self):
        fixed = {
            "n": 10,
            "positive": 2,
            "log_loss": 0.2,
            "brier": 0.03,
            "ece": 0.02,
            "average_precision": 0.9,
        }
        panel.check_control(fixed, fixed)
        for key in fixed:
            with self.assertRaises(ValueError):
                panel.check_control(fixed | {key: 0}, fixed)

    def test_paired_contrasts(self):
        a = np.array([[0.05, 0.3], [0.06, 0.4], [0.04, 0.2]])
        b = a[::-1].copy()
        report = panel.contrasts({"splink": a, "equality": a, "overlap": b, "joint": a})
        self.assertEqual(len(report), 11)
        np.testing.assert_array_equal(report["joint_minus_overlap"], a - b)
        np.testing.assert_array_equal(report["overlap_minus_equality"], b - a)
        np.testing.assert_array_equal(report["overlap_minus_splink"], b - a)
        for margin in (2, 5):
            np.testing.assert_array_equal(
                report[f"joint_minus_splink_{margin}pct"], a - (1 + margin / 100) * a
            )
