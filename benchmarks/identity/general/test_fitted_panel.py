"""Panel-level F3 controls and loss contrasts."""

import unittest
from unittest.mock import patch

import numpy as np

from . import fitted_panel as panel
from .splits import InsufficientFrame
from .test_fitted_grid import groups


class PanelTests(unittest.TestCase):
    def test_pairing(self):
        names = (
            "distortion",
            "cardinality",
            "joint",
            "fixed",
            "splink",
            "f2",
            "prevalence",
        )
        draws = {
            k: np.arange(6).reshape(3, 2) * 0.02 + i * 0.01 for i, k in enumerate(names)
        }
        contrasts = panel.contrasts(draws)
        self.assertEqual(len(contrasts), 15)
        for k in ("distortion", "cardinality", "joint"):
            np.testing.assert_array_equal(
                contrasts[k + "_minus_fixed"], draws[k] - draws["fixed"]
            )
        for name in ("splink", "f2", "prevalence"):
            for margin in (2, 5):
                np.testing.assert_array_equal(
                    contrasts[f"joint_minus_{name}_{margin}pct"],
                    draws["joint"] - (1 + margin / 100) * draws[name],
                )

    def test_control_failure_invalidates_the_experiment(self):
        with (
            patch.object(panel, "evaluate", side_effect=ArithmeticError("control")),
            self.assertRaises(ArithmeticError),
        ):
            panel.run("sn", False)

    def test_numerical_refusal_still_requires_verified_controls(self):
        train, test = groups(20), groups(8)
        frozen = {
            "protocol": "F2",
            "dataset": "sn",
            "selection": panel.SPEC,
            "seed": panel.forest.SEED,
            "training": 20,
            "roster": 8,
            "units": 4,
            "universe": "cross_source",
            "stream": 100 + list(panel.DOMAINS).index("sn"),
            "resamples": panel.evaluation.BOOT,
            "diagnostics": {"joint": {"orders": 100}},
        }
        data, frozen["projection"] = panel.token_copy.request(train, test.records)
        _, _, frozen["per_arm"] = panel.token_copy.channel(data | {"arm": "joint"})
        pred = (np.full(16, 0.25), np.full(16, 0.75))
        with (
            patch.object(panel, "frame", return_value=(train, test, {"units": 4})),
            patch.object(panel, "reference", return_value=frozen),
            patch.object(panel, "structured", return_value=pred),
            patch.object(
                panel.fitted_copy, "compute", side_effect=ArithmeticError("private")
            ),
            patch.object(panel, "_verify") as verify,
        ):
            result = panel.run("sn", False)
            verify.assert_called_once()
            self.assertEqual(result["refusal"], "numerical")
            self.assertNotIn("private", str(result))
            verify.side_effect = ValueError("changed reference")
            with self.assertRaises(ValueError):
                panel.run("sn", False)

    def test_refusals(self):
        for exc, reason in ((InsufficientFrame, "insufficient_support"),):
            with patch.object(panel, "evaluate", side_effect=exc("confidential")):
                out = panel.run("sn", False)
                self.assertEqual(out["refusal"], reason)
                self.assertNotIn("confidential", str(out))
                self.assertTrue(out["abstain"])
                self.assertFalse(out["publication"])
        with (
            patch.object(panel, "evaluate", side_effect=ValueError("authority")),
            self.assertRaises(ValueError),
        ):
            panel.run("sn", False)
        with self.assertRaises(ValueError):
            panel.run("cora", True)
