"""Small indexed cross-source and synthetic universes."""

import unittest
from types import SimpleNamespace

from general.retrieval import indexed, synthetic
from general.sources import Row


class Retrieval(unittest.TestCase):
    def test_synthetic(self):
        rows = [
            SimpleNamespace(fields=f)
            for f in [(1, None, 0), (1, None, 2), (0, None, 1)]
        ]
        report = synthetic(rows, [0, 0, 1])
        self.assertEqual(report["candidates"], 1)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["fields"][1]["hits"], 0)
        self.assertEqual(report["fields"][0]["exclusive"], 1)

    def test_indexed(self):
        rows = tuple(
            Row(i, s, (text, None))
            for i, (s, text) in enumerate(
                [(0, "big title"), (1, "big title"), (1, "zoo")]
            )
        )
        result = indexed(rows, {(0, 1)}, None)
        self.assertEqual(result["possible"], 2)
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["scored"], result["candidates"])
        with self.assertRaises(ValueError):
            indexed(rows, {(1, 2)}, None)

    def test_listed_index_uses_bounded_left_batches(self):
        rows = tuple(Row(i, int(i == 3501), ("abc", "def")) for i in range(3502))
        edges = frozenset({(0, 3501), (3500, 3501)})
        result = indexed(rows, edges, edges)
        self.assertEqual(result["hits"], 2)
        self.assertEqual(result["listed_candidates"], 2)
        self.assertEqual(result["candidates"], 3501)
        self.assertFalse(result["passed"])
        self.assertEqual(result["providers"]["title_words"]["misses"], 0)
        with self.assertRaises(ValueError):
            indexed(rows, edges, None)
