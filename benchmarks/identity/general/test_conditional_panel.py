"""Private F4 controls and paired factorial design."""

import unittest
from unittest.mock import patch

import numpy as np

from . import conditional_panel as p
from . import fitted_copy, forest, token_copy
from . import fitted_panel as f3
from .splits import InsufficientFrame, closed_groups
from .test_fitted_grid import groups


class PanelTests(unittest.TestCase):
    def test_interaction(self):
        names = ("CC", "CJ", "JC", "JJ", "fixed", "splink", "prevalence", "f2")
        d = {
            k: np.arange(6).reshape(3, 2) * 0.02 + i**2 * 0.01
            for i, k in enumerate(names)
        }
        contrasts = p.contrasts(d)
        self.assertEqual(len(contrasts), 18)
        np.testing.assert_array_equal(
            contrasts["interaction"], (d["CC"] - d["JC"]) - (d["CJ"] - d["JJ"])
        )
        for key in ("fixed", "splink", "prevalence", "f2"):
            np.testing.assert_array_equal(
                contrasts["CC_minus_" + key + "_5pct"], d["CC"] - 1.05 * d[key]
            )

    def test_denial(self):
        with self.assertRaises(ValueError):
            p.run("sn", "third")
        with patch.object(f3, "prepare", side_effect=InsufficientFrame("secret")):
            result = p.run("abt-buy", "third")
            self.assertEqual(result["refusal"], "insufficient_support")
            self.assertTrue(result["abstain"])
            self.assertNotIn("secret", str(result))
        with (
            patch.object(f3, "prepare", side_effect=ArithmeticError("historical")),
            self.assertRaises(ArithmeticError),
        ):
            p.run("sn", "original")
        for changed in (
            {"a": [True, 3.0]},
            {"a": [1, 3.01]},
            {"a": [1]},
            {"a": [1, 3.0], "new": 4},
        ):
            with self.assertRaises(ValueError):
                p.compare({"a": [1, 3.0]}, changed)

    def test_frozen_predictions_and_controls(self):
        a, t, u = groups(10), groups(6), groups(8)
        x, _ = token_copy.request(a, t.records)
        y, _ = token_copy.request(a, u.records)
        td, ud = forest.orders(6)[:2], forest.orders(8)[:3]
        study = fitted_copy.compute(x, closed_groups(t), y, u.pairs(), td, ud)
        with patch.object(p.c, "assess", wraps=p.c.assess) as check:
            out = p.forecast(study, x, closed_groups(t), td, y, ud, closed_groups(u))
            self.assertEqual(len(out[0]), 4)
            self.assertTrue(
                all(
                    not v.tails.flags.writeable
                    for v in check.call_args.args[1].values()
                )
            )
            self.assertEqual(set(out[1]["partition"]), {"CC", "CJ", "JC", "JJ"})
        with patch.object(p.c, "native", side_effect=ArithmeticError("private")):
            self.assertIsNone(
                p.forecast(study, x, closed_groups(t), td, y, ud, closed_groups(u))
            )
        with (
            patch.object(p.c, "native", side_effect=ValueError("authority")),
            self.assertRaises(ValueError),
        ):
            p.forecast(study, x, closed_groups(t), td, y, ud, closed_groups(u))
