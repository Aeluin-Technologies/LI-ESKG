"""Recovery and evaluation controls for the fixed source grid."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from . import resolution_panel as p
from . import resolution_recovery as r


class PanelTest(unittest.TestCase):
    def test_digest(self):
        pin = {
            p.REVISION[:7]: {
                "commit": p.REVISION,
                "sha256": {"nested_original_sn": "bad"},
            }
        }
        with (
            patch.object(p.k2, "reference", return_value={}),
            patch.object(
                p.SNAPSHOTS.__class__,
                "read_bytes",
                side_effect=[b"{}", json.dumps(pin).encode()],
            ),
            self.assertRaisesRegex(ValueError, "unverified"),
        ):
            p.reference("sn", "original")

    def test_differences(self):
        draws = {
            k: np.full((2001, 2), i + 1.0)
            for i, k in enumerate(
                ("splink", "first_joint", "second_joint", "first_cut", "second_cut")
            )
        }
        diff = p.contrasts(draws)
        self.assertEqual(len(diff), 8)
        np.testing.assert_array_equal(diff["first_cut_minus_joint"], 2.0)
        np.testing.assert_allclose(diff["second_cut_minus_splink_2pct"], 3.98)

    def test_recovery(self):
        tied = np.zeros((1000, 4))
        for i in range(4):
            x = r.metrics(tied, i, True)
            self.assertFalse(x["screen"])
            self.assertEqual(x["ties"], 1000)
            self.assertIsNone(x["median"])
            self.assertEqual(x["coverage"], [1.0, 1.0])
        tied[:, 1] = 12
        with self.assertRaises(ArithmeticError):
            r.metrics(tied, 1, True)
        x = r.metrics(tied, 1, False)
        self.assertEqual(x["correct"], 1000)
        self.assertEqual(x["coverage"], [1.0, 1.0])
        self.assertEqual(r.metrics(tied, 2, False)["coverage"], [0.0, 0.0])
