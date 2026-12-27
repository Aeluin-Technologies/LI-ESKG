"""Oracle checks for lower bounds on the exact literal target."""

import math
import unittest
from itertools import combinations

from . import orbit
from .test_literal import case, direct, solve


class Orbits(unittest.TestCase):
    def test_exact_on_full_roster_before_restriction(self):
        rows = [
            ["A", "X"],
            ["λ", "X"],
            ["", "X"],
            ["z", None],
            ["b", None],
            ["b", "x"],
            ["b", "y"],
        ]
        for roster in (rows, rows[::-1]):
            queries = list(combinations(range(len(roster)), 2))
            exact, _ = direct(roster, True)
            rust = solve(case(roster))
            for coarse in (False, True):
                ids = orbit.signatures(roster, coarse)
                reference = {}
                for k, (i, j) in enumerate(queries):
                    key = orbit.cell(ids, i, j)
                    self.assertEqual(key, orbit.cell(ids, j, i))
                    for same, name in ((True, "probabilities"), (False, "complements")):
                        mass = math.fsum(
                            v for z, v in exact.items() if (z[i] == z[j]) == same
                        )
                        self.assertLess(abs(rust[name][k] - mass), 1e-10)
                        self.assertLess(
                            abs(reference.setdefault((key, same), mass) - mass), 1e-10
                        )
        tags = orbit.signatures(rows, True)
        self.assertEqual(tags[0], tags[2])
        self.assertNotEqual(tags[3], tags[4])
        self.assertNotEqual(tags[4], tags[5])
        self.assertEqual(tags[5], tags[6])
        self.assertNotEqual(
            orbit.signatures(rows, False)[0], orbit.signatures(rows, False)[1]
        )
        self.assertNotEqual(*orbit.signatures([[None, None], ["", None]], True))

    def test_intersection_and_permutation(self):
        rows = [["x", "a"], ["y", "a"], ["z", "b"], ["w", "b"]]
        queries = [(0, 2), (0, 3), (1, 2), (1, 3)]
        links = frozenset({(1, 2)})
        for data, truth in ((rows, links), (rows[::-1], frozenset({(0, 3)}))):
            exact = orbit.floor(orbit.signatures(data, False), queries, truth)
            self.assertEqual(exact["brier"], 0)
            self.assertEqual(exact["log_loss"], 0)
            bound = orbit.floor(orbit.signatures(data, True), queries, truth)
            self.assertEqual(bound["cells"], 1)
            self.assertEqual(bound["mixed_queries"], 4)
            self.assertEqual(bound["mixed_positives"], 1)
            self.assertEqual(bound["brier"], 3 / 16)
            self.assertLess(
                abs(bound["log_loss"] - (math.log(4) + 3 * math.log(4 / 3)) / 4), 1e-10
            )

    def test_reject_ambiguous_frames(self):
        for rows in (
            [[None]],
            [["abcd", None]] * 2,
            [[None, None]] * 513,
            [[True, None]] * 2,
        ):
            with self.assertRaises(ValueError):
                orbit.signatures(rows, True)
        for queries in ([], [(1, 0)], [(0, 1), (0, 1)], [(0, 2)]):
            with self.assertRaises(ValueError):
                orbit.floor([0, 1], queries, frozenset())
        with self.assertRaises(ValueError):
            orbit.floor([0, 1, 2], [(0, 1)], frozenset({(0, 2)}))
        self.assertEqual(orbit.exceeds(0.0102, 0.01, 0.02), "boundary")
        self.assertEqual(orbit.exceeds(0.0106, 0.01, 0.05), "excluded")
        self.assertEqual(orbit.exceeds(0.01, 0.01, 0.05), "not_excluded")
        for value in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                orbit.exceeds(value, 0.01, 0.05)
