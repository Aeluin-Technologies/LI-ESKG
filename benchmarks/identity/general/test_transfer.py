"""Fixed-rate cells must not accept controls, resolutions or grants."""

import json
import math
import unittest
from unittest.mock import patch

import licorne
import numpy as np

from .continuous_rates import Audit
from .nested_oracle import cases
from .test_nested import call, request
from .transfer_model import Study, estimate, normalize
from .transfer_training import (
    _partition,
    compress,
    conditional,
    integrate,
    learn,
    moments,
    positive_weights,
    weighted,
)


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


class TransferHostTest(unittest.TestCase):
    def test_explicit_moments(self):
        d = next(cases())
        audit = Audit()
        p, coarse, fine = learn(d, audit)
        self.assertEqual((len(coarse.points), len(fine.points)), (16, 36))
        for point in fine.points:
            x = d.solve_at(tuple(point.tolist()))
            self.assertAlmostEqual(
                x.audit["training"], conditional(d, point), places=10
            )
        for k in (1, 4, 0):
            with self.assertRaises(ValueError):
                compress(p, k, {0}, audit)
        with self.assertRaises(ValueError):
            compress(p, 3, {2}, audit)
        with self.assertRaises(ValueError):
            integrate(d, 64, audit)

    def test_refuse_stale_wire(self):
        d = next(cases())
        for rates in ((True, 0.5), (1e-9, 0.6), (float("nan"), 0.6), [0.1, 0.5]):
            with self.assertRaises(ValueError):
                d.solve_at(rates)
        bridge = licorne.general_nested_v3
        for change in (
            {"cell": [0.25, 0.5]},
            {"origin": "private_nested_v1"},
            {"abstain": False},
            {"resolution": []},
            {"groups": []},
            {"bytes": 1},
        ):

            def alter(raw, change=change):
                return json.dumps(json.loads(bridge(raw)) | change)

            with (
                patch.object(licorne, "general_nested_v3", alter),
                self.assertRaises(ValueError),
            ):
                d.solve_at((0.25, 0.75))


class TransferBoundaryTest(unittest.TestCase):
    def test_disagreeing_unique_parents_at_upper_boundary(self):
        f = 1 - 1e-8
        response = fixed(
            request() | {"parent": [0, 1], "coarse": [0.25, 0.25], "cell": [f, f]}
        )
        ratio = ((1 - f) / 2) * (1 + (1 + f) / 2)
        self.assertLess(
            abs(math.log(response["tails"][0][2]) - math.log(ratio / (2 + ratio))),
            1e-10,
        )

    def test_positive_extreme_coefficients_and_nonempty_intervals(self):
        audit = Audit()
        x = np.array([0.25, 0.75])
        for log in ([-1000.0, 0.0], [0.0, -1000.0]):
            self.assertEqual(
                _partition(x, np.array(log), 1, audit), [slice(0, 1), slice(1, 2)]
            )
        f = 1 - 1e-8
        m = moments(np.full((1, 2), f), np.array([1.0]), audit)
        self.assertLess(
            abs(math.log(m.redraw[0, 1]) - math.log((1 - f) * (3 + f) / 4)), 1e-10
        )
        self.assertLess(
            abs(math.log(m.partial[0, 1]) - math.log((1 - f) * (1 + 3 * f) / 4)), 1e-10
        )

    def test_loss_accounting(self):
        audit = Audit()
        w, _ = positive_weights(np.array([0.0, 0.0, -745.0, -900.0]), audit)
        self.assertEqual(audit.underflow["weights"], 1)
        self.assertEqual(audit.underflow["weights_division"], 1)
        weighted(np.array([np.nextafter(0.0, 1.0)]), np.array([0.125]), audit)
        self.assertEqual(audit.underflow["products"], 1)
        with self.assertRaises(ArithmeticError):
            normalize(np.array([[0.0, 1.0]]), audit)
        with self.assertRaises(ArithmeticError):
            normalize(np.array([[0.9, 0.9]]), audit)
        self.assertAlmostEqual(float(w.sum()), 1.0)

    def test_reject_dispatch_and_stop_at_cancellation(self):
        d = next(cases())
        q = [(0, 1)]
        study = Study(d, q)
        study.charges["calls"] = 85
        with self.assertRaises(ValueError):
            study.evaluate(np.array([0.5, 0.5]))
        with (
            patch.object(
                licorne, "general_nested_v3", side_effect=KeyboardInterrupt
            ) as mock,
            self.assertRaises(KeyboardInterrupt),
        ):
            estimate(d, q)
        self.assertEqual(mock.call_count, 1)
        with self.assertRaises(ValueError):
            estimate(d, [(0, 2)])
        with self.assertRaises(ValueError):
            estimate(d, [])
