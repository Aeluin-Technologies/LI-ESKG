"""K5 fourth-frame admission and paired estimates."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from . import transfer_panel as k5
from .test_fitted_grid import groups


class PanelTest(unittest.TestCase):
    def test_digest(self):
        pin = {
            k5.REVISION[:7]: {
                "commit": k5.REVISION,
                "sha256": {"resolution_original_sn": "bad"},
            }
        }
        with (
            patch.object(k5.k3, "reference", return_value={}),
            patch.object(
                k5.SNAPSHOTS.__class__,
                "read_bytes",
                side_effect=[b"{}", json.dumps(pin).encode()],
            ),
            self.assertRaisesRegex(ValueError, "unverified"),
        ):
            k5.reference("sn", "original")

    def test_fourth_support(self):
        with self.assertRaises(ValueError):
            k5.fourth("sn")
        train, first = k5.fitted_frames.folds(groups(40))
        with patch.object(k5, "frame", return_value=(train, first, {})):
            with (
                patch.object(k5, "load_public", return_value=groups(40)),
                self.assertRaises(k5.fitted_frames.InsufficientFrame),
            ):
                k5.fourth("abt-buy")
            with patch.object(k5, "load_public", return_value=groups(1064)):
                self.assertIsNone(k5.fourth("abt-buy"))
            with (
                patch.object(k5, "load_public", return_value=groups(1072)),
                patch.object(k5.anchor, "structured", return_value=None),
            ):
                a, t, u, queries, _, meta = k5.fourth("abt-buy")
                self.assertEqual(len(u.records), 8)
                self.assertEqual((len(queries), len(u.annotation)), (16, 4))
                self.assertFalse(
                    set(u.records).intersection(a.records + t.records + first.records)
                )
                self.assertEqual(
                    meta["stream"], 400 + list(k5.DOMAINS).index("abt-buy")
                )
        with (
            patch.object(k5, "frame", return_value=(train, train, {})),
            patch.object(k5, "load_public", return_value=groups(1072)),
            self.assertRaises(ValueError),
        ):
            k5.fourth("abt-buy")

    def test_contrasts(self):
        draws = {
            k: np.full((2001, 2), i + 1.0)
            for i, k in enumerate(
                (
                    "splink",
                    "grid",
                    "coarse",
                    "fine",
                    "mean",
                    "integrated",
                    "grid_pair",
                    "coarse_pair",
                    "fine_pair",
                    "prevalence",
                )
            )
        }
        values = k5.contrasts(draws)
        self.assertEqual(len(values), 14)
        np.testing.assert_array_equal(values["fine_minus_fine_pair"], -5.0)
        np.testing.assert_allclose(values["integrated_minus_splink_2pct"], 4.98)
        np.testing.assert_allclose(values["fine_minus_splink_5pct"], 2.95)
