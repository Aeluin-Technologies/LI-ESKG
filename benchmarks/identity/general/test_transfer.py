"""Fixed-rate cells must not accept controls, resolutions or grants."""

import json
import unittest

import licorne

from .test_nested import call, request


def fixed(payload):
    return json.loads(licorne.general_nested_v3(json.dumps(payload)))


class TransferTest(unittest.TestCase):
    def test_control_cells(self):
        for name, rates in zip(
            ("low_low", "low_high", "high_low", "high_high"),
            ([0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]),
            strict=True,
        ):
            original = call(request() | {"cell": name})
            r = fixed(request() | {"cell": rates})
            self.assertEqual(
                r, original | {"cell": rates, "origin": "private_nested_v3"}
            )
            self.assertIs(r["publishable"], False)
            self.assertIs(r["abstain"], True)

    def test_closed_request(self):
        obj = request() | {"cell": [0.13, 0.97]}
        for cell in (
            "partial",
            "low_low",
            [],
            [0.5],
            [0.5, 0.5, 0.5],
            [True, 0.4],
            [".5", 0.4],
            [0, 0.4],
            [0.4, 1.0],
            [1e-9, 0.1],
            [0.5, 1 - 1e-9],
            [0.5, float("nan")],
        ):
            with self.assertRaises(ValueError):
                fixed(obj | {"cell": cell})
        for change in (
            {"weights": [0.5]},
            {"resolution": "ordered"},
            {"u_labels": [0, 1]},
            {"publishable": True},
            {"work": 1},
            {"bytes": 1},
            {"train_sources": [2, 1]},
            {"labels": [1, 1]},
            {"selection": None},
        ):
            with self.assertRaises(ValueError):
                fixed(obj | change)
        for func in (licorne.general_nested_v1, licorne.general_nested_v2):
            with self.assertRaises(ValueError):
                func(json.dumps(obj))
        for raw in (
            '{"cell":[0.5,0.5],' + json.dumps(obj)[1:],
            json.dumps(list(obj.values())),
        ):
            with self.assertRaises(ValueError):
                licorne.general_nested_v3(raw)

    def test_saturated(self):
        for rates in ([1e-8, 1 - 1e-8], [1 - 1e-8, 1e-8]):
            x = fixed(
                request()
                | {
                    "cell": rates,
                    "fine": [1.0],
                    "coarse": [1.0],
                    "parent": [0],
                    "training": [0, 0],
                    "observed": [0, 0],
                }
            )
            self.assertAlmostEqual(x["tails"][0][2], 1 / 3)
            self.assertNotIn("resolution", x)
