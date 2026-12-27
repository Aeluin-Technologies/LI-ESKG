"""Panel-level qualification boundaries for K1."""

import unittest
from unittest.mock import patch

import numpy as np

from . import key_model
from . import key_panel as panel
from .key_model import DEPTHS, RATES, Dictionary, fit, project
from .sources import Row
from .test_key import request


class K1Panel(unittest.TestCase):
    def test_reject_changed_archive(self):
        import json

        with (
            patch.object(
                panel.SNAPSHOTS.__class__,
                "read_bytes",
                side_effect=[
                    b"{}",
                    json.dumps(
                        {
                            panel.REVISION[:7]: {
                                "commit": panel.REVISION,
                                "sha256": {"conditional_original_sn": "incorrect"},
                            }
                        }
                    ).encode(),
                ],
            ),
            self.assertRaisesRegex(ValueError, "unqualified control"),
        ):
            panel.reference("sn", "original")

    def test_batches(self):
        draws = {name: np.zeros((2001, 2)) for name in panel.CONTROLS}
        draws.update(
            {
                f"{rate}{x}{y}": np.full((2001, 2), 1 + i)
                for rate in RATES
                for i, (x, y) in enumerate(DEPTHS)
            }
        )

        def batch(_groups, _pairs, _truth, part, *, stream):
            self.assertEqual(stream, 107)
            return part

        with patch.object(panel.evaluation, "bootstrap", side_effect=batch):
            out = panel.aligned([], [], [], draws, 107)
            self.assertEqual(len(panel.contrasts(out)), 43)
            np.testing.assert_array_equal(
                panel.contrasts(out)["fixed_33_minus_11"], np.full((2001, 2), 3.0)
            )
        with (
            patch.object(
                panel.evaluation,
                "bootstrap",
                side_effect=[draws, draws | {"splink": np.ones((2001, 2))}],
            ),
            self.assertRaises(ArithmeticError),
        ):
            panel.aligned([], [], [], draws, 107)
        with self.assertRaises(ValueError):
            panel.reference("cora", "third")

    def test_consumer(self):
        data = request()
        for change in (
            {"work": 0},
            {"bytes": 0},
            {"groups": [0, 1]},
            {"groups": [False, False]},
            {"training": [True, 0.5, 0.25]},
            {"tails": [[False, 0, 0.6, 0.4]]},
            {"publishable": True},
            {"abstain": False},
            {"tails": [[0, 0, 1, 0]]},
        ):
            old = key_model.licorne.general_key_v1

            def wrong(s, change=change, old=old):
                import json

                return json.dumps(json.loads(old(s)) | change)

            with (
                patch.object(key_model.licorne, "general_key_v1", side_effect=wrong),
                self.assertRaises(ValueError),
            ):
                key_model.solve(
                    data["training"],
                    data["labels"],
                    data["observed"],
                    data["masses"],
                    data["rate"],
                )

    def test_background_restoration(self):
        rows = (
            Row(0, 0, ("top", "test")),
            Row(1, 1, ("top", "test")),
            Row(2, 1, ("zzz", None)),
        )
        x = project(rows)
        q = Dictionary(rows)
        for d in DEPTHS:
            forecast = fit(q, x, [0, 0, 1], x, d, "integrated")
            self.assertAlmostEqual(
                forecast.audit["log_predictive"] - forecast.audit["prediction"][0],
                q.complete(x),
            )
            self.assertAlmostEqual(
                forecast.audit["log_training"] - forecast.audit["training"][0],
                q.complete(x),
            )
            self.assertTrue(
                all(y > 0 for tails in forecast.table.values() for y in tails)
            )
