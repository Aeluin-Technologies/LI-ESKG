"""Private F2 projection, directed posterior and failure checks."""

import unittest
from itertools import combinations

import numpy as np

from . import forest, token_copy
from .sources import Row
from .test_token_wire import example


class CopyTests(unittest.TestCase):
    def test_tokens(self):
        rows = (
            Row(0, 0, (None, "")),
            Row(1, 1, ("  café   café αβγδεζηθι a b c", " 𐤀 ")),
        )
        fields, stats = token_copy.project(rows)
        self.assertEqual(
            fields, [[None, []], [["café", "café", "αβγδεζηθ", "a", "b"], ["𐤀"]]]
        )
        self.assertEqual(
            stats,
            [
                {"absent": 1, "long_tokens": 1, "long_sequences": 1},
                {"absent": 0, "long_tokens": 0, "long_sequences": 0},
            ],
        )
        for bad in ((Row(0, 0, ("a", "b")),), (Row(0, 0, ("\ud800", None)),) * 2):
            with self.assertRaises(ValueError):
                token_copy.project(bad)

    def test_neutral_and_validation(self):
        n = 6
        queries = list(combinations(range(n), 2))
        w = 1.0 - np.eye(n)
        design = forest.orders(n)
        for o in (design, design[:2] * 2):
            (p, c), info = token_copy.solve(w, 0.0, o, queries)
            np.testing.assert_allclose(p, 1 / (n + 1), atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(c, n / (n + 1), atol=1e-12, rtol=0.0)
            self.assertLess(abs(info["log_evidence"]), 1e-12)
            self.assertLess(abs(info["effective_orders"] - len(o)), 1e-10)
        for matrix in (np.eye(n), w * 0, w * np.nan, w[:-1], w + 1):
            with self.assertRaises(ValueError):
                token_copy.solve(matrix, 0.0, design, queries)
        for orders in ([], design * 2, [[0] * n], [[0, 1, 2, 3, 4, True]]):
            with self.assertRaises(ValueError):
                token_copy.solve(w, 0.0, orders, queries)
        for bad in ([], [(0, 1)] * 2, [(0, n)], [(1, 0)]):
            with self.assertRaises(ValueError):
                token_copy.solve(w, 0.0, design, bad)

    def test_relabeling(self):
        req = example()
        req["rows"] = req["training"]
        w, log, meta = token_copy.channel(req)
        req["rows"] = req["rows"][::-1]
        other, root, again = token_copy.channel(req)
        self.assertEqual(meta, again)
        self.assertLess(abs(log - root), 1e-10)
        np.testing.assert_allclose(other, w[::-1, ::-1], rtol=1e-12, atol=0)
