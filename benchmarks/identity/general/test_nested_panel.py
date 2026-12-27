"""K2 host boundaries and matched bootstrap checks."""

import json
import unittest
from itertools import combinations
from unittest.mock import patch

import licorne
import numpy as np

from . import nested_panel as panel
from .nested_model import Design
from .sources import Row
from .test_nested import request


class Checks(unittest.TestCase):
    def test_batches(self):
        const = np.ones((2001, 2))
        controls = {k: const for k in panel.CONTROLS}
        first = {f"first_{k}": 2 * const for k in panel.ARMS}
        second = {f"second_{k}": 3 * const for k in panel.ARMS}
        with patch.object(
            panel.evaluation,
            "bootstrap",
            side_effect=[controls | first, controls | second],
        ):
            d = panel.aligned([], [], [], controls | first | second, 100)
            c = panel.contrasts(d)
            self.assertEqual(len(c), 56)
            np.testing.assert_array_equal(c["first_minus_second_equal"], -const)
            np.testing.assert_array_equal(
                c["second_partial_minus_fixed33_5pct"], 1.95 * const
            )
        with (
            patch.object(
                panel.evaluation,
                "bootstrap",
                side_effect=[
                    controls | first,
                    controls | second | {"fixed33": 2 * const},
                ],
            ),
            self.assertRaises(ArithmeticError),
        ):
            panel.aligned([], [], [], controls | first | second, 100)

    def test_reject_substitution(self):
        with (
            patch.object(panel.anchor, "reference", return_value={}),
            patch.object(
                panel.SNAPSHOTS.__class__,
                "read_bytes",
                side_effect=[
                    b"{}",
                    json.dumps(
                        {
                            panel.REVISION[:7]: {
                                "commit": panel.REVISION,
                                "sha256": {"key_original_cora": "invalid"},
                            }
                        }
                    ).encode(),
                ],
            ),
            self.assertRaisesRegex(ValueError, "unverified control"),
        ):
            panel.reference("cora", "original")

    def test_consumer(self):
        d = Design(
            **{
                k: v
                for k, v in request().items()
                if k not in ("selection", "cell", "work", "bytes")
            }
        )
        native = licorne.general_nested_v1
        for change in (
            {"cell": "joint"},
            {"groups": [False, True]},
            {"tails": [[0, 1, 1.0, 0.0]]},
            {"tails": []},
            {"training": False},
            {"work": 0},
            {"bytes": 0},
            {"publishable": True},
            {"abstain": False},
            {"labels": []},
            {"dropped": [False, 0, 0]},
        ):

            def wrong(x, change=change):
                return json.dumps(json.loads(native(x)) | change)

            with (
                patch.object(licorne, "general_nested_v1", side_effect=wrong),
                self.assertRaises(ValueError),
            ):
                d.solve("partial")

    def test_two_projections(self):
        a = (Row(0, 0, ("abc", "def")), Row(1, 1, (None, "ghi")))
        t = (Row(2, 0, ("abc", "abc")), Row(3, 1, ("def", "abc")))
        u = (
            Row(4, 0, ("abc", "")),
            Row(5, 1, ("abc", "abc")),
            Row(6, 1, (None, "abc")),
            Row(7, 0, ("abc", "abc")),
        )
        preds, audits = panel.predict(a, t, [0, 0], u, list(combinations(range(4), 2)))
        self.assertEqual(len(preds), 9)
        for audit in audits.values():
            self.assertEqual(len(audit["cells"]), 9)
            self.assertLess(audit["max_log_control_error"], 1e-10)
            self.assertLess(audit["cells"]["pooled"]["log_prediction"], 0)
