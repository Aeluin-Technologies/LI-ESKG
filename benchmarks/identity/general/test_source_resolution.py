"""Source-design checks, sensitivity and substitution boundaries."""

import json
import unittest
from unittest.mock import patch

import licorne
import numpy as np

from .nested_model import Design
from .source_resolution import check_equivalence, evaluate, vertices
from .test_nested import request


def example():
    return Design(
        **{
            k: v
            for k, v in request().items()
            if k not in ("selection", "cell", "work", "bytes")
        }
    )


class SourceTest(unittest.TestCase):
    def test_substitution(self):
        d = example()
        native = licorne.general_nested_v2
        for change in (
            {"resolution": ["ordered"] * 3},
            {"origin": "private_nested_v1"},
            {"groups": [False, True]},
            {"tails": []},
            {"publishable": True},
            {"abstain": False},
            {"u_labels": [0, 0]},
            {"cell": "low_low"},
            {"bytes": 0},
            {"work": False},
        ):

            def wrong(x, change=change):
                return json.dumps(json.loads(native(x)) | change)

            with (
                patch.object(licorne, "general_nested_v2", side_effect=wrong),
                self.assertRaises(ValueError),
            ):
                d.solve("high_low", inspect_rates=True)

    def test_unordered(self):
        cut, joint, _, audit = evaluate(example(), [(0, 1)])
        self.assertEqual(audit["resolution"], ["unordered"] * 3)
        for k in (cut, joint):
            self.assertAlmostEqual(k.audit["mean"][2], 0, places=13)
            self.assertGreater(k.audit["bounds"][1][2], 0.0)
            self.assertLess(k.audit["bounds"][0][2], 0.0)
            self.assertAlmostEqual(k.audit["max_width"], 0.0, places=13)

    def test_vertices(self):
        for name, n in zip(
            ("none", "source_0", "source_1", "unordered", "ordered"),
            (4, 4, 4, 2, 1),
            strict=True,
        ):
            grid = list(vertices(name))
            self.assertEqual(len(grid), n)
            for x in grid:
                self.assertEqual(x.sum(), 1.0)

    def test_each_stage(self):
        for i in range(3):
            kinds = ["ordered"] * 3
            kinds[i] = "unordered"
            with self.assertRaises(ArithmeticError):
                check_equivalence(kinds, np.arange(4), np.arange(4))
