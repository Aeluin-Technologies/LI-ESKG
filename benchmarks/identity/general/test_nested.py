"""Private K2 admission, oracle reductions and mandatory abstention."""

import json
import math
import unittest

import licorne

from .public import SPEC


def request():
    return {
        "selection": SPEC,
        "cell": "partial",
        "training": [0, 1],
        "labels": [0, 0],
        "train_sources": [0, 1],
        "observed": [0, 1],
        "sources": [0, 1],
        "parent": [0, 0],
        "fine": [0.1, 0.1],
        "coarse": [0.25],
        "work": 60_000_000_000,
        "bytes": 1 << 28,
    }


def call(data):
    return json.loads(licorne.general_nested_v1(json.dumps(data)))


class NestedTest(unittest.TestCase):
    def test_different_second_field(self):
        x = call(request())
        self.assertEqual(x["origin"], "private_nested_v1")
        self.assertIs(x["publishable"], False)
        self.assertIs(x["abstain"], True)
        self.assertEqual(len(x["tails"]), 1)
        self.assertAlmostEqual(x["training"], math.log(27 / 16), places=13)
        self.assertAlmostEqual(x["prediction"], math.log(59 / 48), places=13)
        _, _, p, q = x["tails"][0]
        self.assertAlmostEqual(p, 27 / 59, places=13)
        self.assertAlmostEqual(q, 32 / 59, places=13)
        joint = call(request() | {"cell": "joint"})
        self.assertAlmostEqual(joint["tails"][0][2], 3 / 11, places=13)

    def test_refusals(self):
        for change in (
            {"selection": SPEC | {"profile": "general_clustering"}},
            {"selection": list(SPEC.values())},
            {"selection": SPEC | {"profile": {"standard_entity_resolution": None}}},
            {"cell": "arbitrary"},
            {"cell": {"partial": None}},
            {"train_sources": [0, 2]},
            {"sources": [0, True]},
            {"sources": [1]},
            {"fine": [0.1, 0.2]},
            {"fine": [1e-201, 0.2]},
            {"fine": [0, 0.2]},
            {"fine": [0.2, float("nan")]},
            {"coarse": [1.01]},
            {"coarse": [0.1, 0.2]},
            {"parent": [1, 1]},
            {"parent": [0]},
            {"parent": [0, 1], "coarse": [0.8, 0.7]},
            {"parent": [0, 1], "coarse": [1e-190, 0.7], "fine": [1.1e-190, 0.1]},
            {"training": [1, 0]},
            {"labels": [1, 1]},
            {"observed": [1]},
            {"observed": [0, 2]},
            {"observed": [0] * 513, "sources": [0] * 513},
            {"eligible": True},
            {"truth": [1, 2]},
            {"work": 60_000_000_001},
            {"bytes": (1 << 28) + 1},
        ):
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                call(request() | change)
        for raw in (
            json.dumps(list(request().values())),
            '{"cell":"partial",' + json.dumps(request())[1:],
        ):
            with self.assertRaises(ValueError):
                licorne.general_nested_v1(raw)
        x = call(request())
        for field in ("work", "bytes"):
            self.assertEqual(x, call(request() | {field: x[field]}))
            with self.assertRaises(ValueError):
                call(request() | {field: x[field] - 1})

    def test_rare_tail(self):
        x = call(
            request() | {"fine": [1e-190, 0.1], "observed": [0, 0], "cell": "joint"}
        )
        self.assertAlmostEqual(math.log(x["tails"][0][3]), math.log(8e-190), places=10)

    def test_saturated(self):
        for k in (3, 512):
            x = call(
                request()
                | {
                    "training": [0, 0],
                    "observed": [0] * k,
                    "sources": [0] * k,
                    "parent": [0],
                    "fine": [1.0],
                    "coarse": [1.0],
                }
            )
            self.assertLess(abs(x["training"]), 1e-10)
            self.assertLess(abs(x["prediction"]), 1e-10)
            self.assertAlmostEqual(x["tails"][0][2], 1 / (k + 1), places=11)

    def test_mark_preflight(self):
        with self.assertRaises(ValueError):
            call(
                request()
                | {
                    "observed": [i // 2 for i in range(512)],
                    "sources": [i % 2 for i in range(512)],
                    "parent": [0] * 256,
                    "fine": [1 / 256] * 256,
                    "coarse": [1.0],
                }
            )
