"""F4 independence, held-out revival, strict provenance and disjoint frames."""

import json
import math
import unittest
from unittest.mock import patch

import licorne
import numpy as np

from . import conditional as c
from . import fitted_frames
from .splits import InsufficientFrame
from .test_conditional_wire import request, score
from .test_fitted_grid import groups


class ConditionalTests(unittest.TestCase):
    def test_components(self):
        full = groups(1300)
        train, test = fitted_frames.folds(groups(32))
        old = fitted_frames.additional(full, train, test)
        latest = fitted_frames.third(full, train, test, old)
        self.assertEqual(len(latest.records), 512)
        self.assertFalse(
            set(latest.records).intersection(train.records + test.records + old.records)
        )
        self.assertEqual(latest, fitted_frames.third(full, train, test, old))
        with self.assertRaises(ValueError):
            fitted_frames.third(full, train, test, train)
        small = groups(544)
        with self.assertRaisesRegex(ValueError, "changed frozen input"):
            fitted_frames.third(small, train, test, old)
        exhausted = fitted_frames.additional(small, train, test)
        with self.assertRaises(InsufficientFrame):
            fitted_frames.third(small, train, test, exhausted)

    def test_rare_and_dominant(self):
        for partition_minor in (True, False):
            mass = c.Mass(-1800.0, partition_minor)
            a, b = mass.logs()
            self.assertEqual(
                (a, b), (-1800.0, 0.0) if partition_minor else (0.0, -1800.0)
            )
            result = mass.loss(512)
            self.assertIs(result["log_only"], not partition_minor)
            if partition_minor:
                self.assertEqual(result["per_row"], 1800 / 512)
            else:
                self.assertIsNone(result["per_row"])
                self.assertAlmostEqual(result["log_per_row"], -1800.0 - math.log(512))
        data = request(512)
        labels = data.pop("partition")
        orders = data.pop("orders")
        del data["strength"]
        charge = c.native(data, labels, orders)
        self.assertGreater(charge.omitted, 0)
        self.assertLess(charge.events[-1, 0], -2300.0)
        answer = c.score(np.zeros(16), charge.events, c.Audit())
        self.assertTrue(answer.partition_is_minor)
        self.assertLess(answer.log_minor, -1000.0)

    def test_revival_by_score_alone(self):
        s = np.array([0.0, -1200.0])
        events = np.array([c.Mass(-2700.0, True).logs(), c.Mass(-800.0, False).logs()])
        audit = c.Audit()
        mass = c.score(s, events, audit)
        self.assertAlmostEqual(mass.log_minor, -1200.0)
        self.assertTrue(mass.partition_is_minor)
        self.assertGreater(audit.weights, 0)
        for bad in (np.zeros_like(events), events[:1], events + math.inf):
            with self.assertRaises(ValueError):
                c.score(s, bad, audit)
        for v in (0.0, -0.5, math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                c.Mass(v, True)

    def test_provenance(self):
        example = request() | {"strength": "half"}
        raw = score(example)
        labels = example.pop("partition")
        orders = example.pop("orders")
        del example["strength"]
        for change in (
            {"strength": "unit"},
            {"n": True},
            {"m": 0},
            {"origin": "private_token_strength_v1"},
            {"publishable": 0},
            {"abstain": 1},
            {"work": 0},
            {"bytes": 1},
            {"log_root": 1.0},
            {"linked": 1},
            {"grid": raw["grid"][::-1]},
            {"grid": raw["grid"][:3]},
            {"grid": [raw["grid"][0] | {"partition_is_minor": 1}] + raw["grid"][1:]},
            {"extra": 0},
        ):
            with (
                patch.object(
                    licorne,
                    "general_token_partition_v1",
                    return_value=json.dumps(raw | change),
                ),
                self.assertRaises(ValueError),
            ):
                c.native(example, labels, orders)
