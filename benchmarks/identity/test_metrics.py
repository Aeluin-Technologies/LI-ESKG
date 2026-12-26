"""Metamorphic and small exhaustive checks, independent of the inference model."""

import math
import random
import unittest
from itertools import permutations

from metrics import MapAudit, align, potentials, quality


class Measures(unittest.TestCase):
    def test_journal_requires_complete_direct_scores(self) -> None:
        raw = (
            '{"proposal":{"status":"Exact","omitted_mass_bound":0.0,'
            '"candidates":[[0,1]],"basis":{"scores":['
            '{"left":0,"right":1,"log_potential":0.0}]}}}'
        )
        self.assertEqual(potentials(raw, 2), {(0, 1): 0.0})
        with self.assertRaises(ValueError):
            potentials(raw.replace("[[0,1]]", "[]"), 2)

    def test_exact_ties_and_indirect_links(self) -> None:
        audit = MapAudit()
        law = [
            ([0, 0, 0, 0], 0.375),
            ([0, 0, 1, 0], 0.375),
            ([0, 1, 2, 3], 0.25),
        ]
        audit.add([0, 1, 0, 1], law, {(0, 1): 1, (1, 3): 1, (1, 2): -1, (2, 3): 1})
        report = audit.report(4)
        self.assertEqual(report["candidate_recall"], 0.25)
        self.assertEqual(report["within_cohort_recall"], 0.5)
        self.assertEqual(report["conditional_recall"], 1.0)
        self.assertEqual(report["induced_tp"], 1)
        self.assertEqual(report["forced_tp"], 1)
        self.assertEqual(report["forced_fp"], [1, 0, 0, 1])
        self.assertEqual(report["optional_fp"], [1, 1, 0, 0])

    def test_one_ulp_is_not_a_tie(self) -> None:
        audit = MapAudit()
        law = [([0, 0], 0.5), ([0, 1], math.nextafter(0.5, 0.0))]
        audit.add([0, 1], law, {})
        self.assertEqual(audit.report(0)["forced_fp"], [0, 0, 0, 1])
        self.assertIsNone(audit.report(0)["conditional_recall"])
        self.assertIsNone(audit.report(0)["candidate_recall"])

    def test_permutation_and_singletons(self) -> None:
        for truth in [(1, 2, 3), (1, 1, 1), (3, 3, 7, 9, 9)]:
            actual = quality(truth, tuple(17 - v for v in truth))
            for method in ("b3", "ceafe", "lea"):
                self.assertEqual(actual[method], (1.0, 1.0, 1.0))
        split = quality((1, 1), (1, 2))
        self.assertEqual(split["b3"], (1.0, 0.5, 2 / 3))
        self.assertEqual(split["ceafe"], (1 / 3, 2 / 3, 4 / 9))
        self.assertEqual(split["lea"], (0.0, 0.0, 0.0))
        self.assertEqual(split["false_split"], 1.0)

    def test_matching_beats_greedy(self) -> None:
        rng = random.Random(38491)
        for size in range(1, 7):
            for _ in range(12):
                weights = [[rng.random() for _ in range(size)] for _ in range(size)]
                expected = max(
                    math.fsum(row[j] for row, j in zip(weights, p, strict=True))
                    for p in permutations(range(size))
                )
                self.assertAlmostEqual(align(weights), expected)


class Cohorts(unittest.TestCase):
    def test_schedule_preserves_roster_and_requires_direct_evidence(self) -> None:
        from cohorts import schedule
        from retrieval import Row

        rows = (Row("abc def", "", ()),) * 8 + (Row("", "", ()),)
        edges = [(i, i + 1) for i in range(7)] + [(7, 8)]
        result = schedule(rows, edges)
        self.assertEqual(result, schedule(rows, reversed(edges)))
        self.assertEqual(sorted(i for group in result for i in group), list(range(9)))
        self.assertIn((8,), result)
        self.assertTrue(all(1 <= len(group) <= 5 for group in result))
        self.assertEqual(len(schedule(rows, [])), 9)
        self.assertIn((0, 7), schedule(rows, [(0, 7)]))

    def test_diffuse_sensitivity_is_a_mixture_of_partition_laws(self) -> None:
        from itertools import product

        from cohorts import diffuse

        for n in range(2, 6):
            assignments = tuple(product(range(n), repeat=n))
            for same in (0, 1):
                expected = 0.95 * same + 0.05 * sum(
                    a[0] == a[1] for a in assignments
                ) / len(assignments)
                self.assertAlmostEqual(diffuse(n, same), expected)
