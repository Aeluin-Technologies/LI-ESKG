"""Selection provenance and comparison tests independent of inference."""

import unittest
from dataclasses import replace
from itertools import combinations

from population_candidates import extract, report
from retrieval import Row


class IndexedCandidates(unittest.TestCase):
    def test_support(self) -> None:
        rows = (
            Row("alpha beta", "x", ("city",)),
            Row("gamma", "", ()),
            Row("beta alpha", "x", ("city",)),
        )
        graph = extract("fixture", rows)
        self.assertEqual(set(graph.support), {(0, 2)})
        self.assertEqual(set(graph.bins), set(graph.raw))
        self.assertTrue({"postcode", "context", "document"} <= graph.support[0, 2])
        self.assertEqual(graph.pin, extract("fixture", rows).pin)
        self.assertNotEqual(
            graph.pin, extract("fixture", (*rows[:2], replace(rows[2], context=()))).pin
        )
        self.assertNotEqual(graph.pin, extract("other", rows).pin)
        with self.assertRaises(ValueError):
            report(graph, frozenset({(1, 3)}))

    def test_posting_cap(self) -> None:
        rows = tuple(Row(str(i), "", ("common",)) for i in range(65))
        self.assertFalse(extract("crowded", rows).support)
        self.assertEqual(
            set(extract("boundary", rows[:64]).support), set(combinations(range(64), 2))
        )
