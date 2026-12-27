"""Direct generative sums independent of the F1 posterior recurrence."""

import math
import unittest
from collections import defaultdict
from dataclasses import replace
from itertools import combinations, product

import numpy as np

from . import forest as f
from .sources import Population, Row

VALUES = ("", "abc", "abcd", "abce", "λ")
MASS = (0.1, 0.1, 0.2, 0.2, 0.4)
ROWS = (
    ("λ", ""),
    ("abc", None),
    ("abcd", "abc"),
    ("abce", "abc"),
    (None, None),
    ("abcd", "abc"),
    ("", "λ"),
    ("abc", "abc"),
)


def roster(values):
    return tuple(Row(i, i % 2, fields) for i, fields in enumerate(values))


def training():
    return Population(roster(ROWS), frozenset({(2, 3), (0, 7)}), "all_pairs", "toy")


class Finite:
    def mass(self, x, depth):
        return math.fsum(
            p for v, p in zip(VALUES, MASS, strict=True) if v[:depth] == x[:depth]
        )


def example():
    return replace(f.fit(training()), base=(Finite(), Finite()))


def branch(model, pi, history, child, parent):
    """Enumerate possible field values and directly condition by filtering."""

    def emission(k, depth):
        if child[k] is None:
            return 1.0
        anchor = None if parent is None else history[parent][k]
        weight = {
            v: model.strength[k] * p + sum(old[k] == v for old in history)
            for v, p in zip(VALUES, MASS, strict=True)
            if anchor is None or v[:depth] == anchor[:depth]
        }
        return weight.get(child[k], 0.0) / sum(weight.values())

    return math.fsum(
        pi[i, j] * emission(0, a) * emission(1, b)
        for i, a in enumerate((0, 3, 12))
        for j, b in enumerate((0, 3, 12))
    )


def enumerate_worlds(model, pi, rows, order):
    """Evaluate every forest using absolute prior × emission probabilities."""
    x = [rows[i] for i in order]
    n = len(x)
    factors = [
        [
            (n if i == j else 1)
            / (n + i)
            * branch(model, pi, x[:i], child, None if i == j else j)
            for j in range(i + 1)
        ]
        for i, child in enumerate(x)
    ]
    worlds = defaultdict(float)
    for pointers in product(*(range(i + 1) for i in range(n))):
        labels = [0] * n
        mass = 1.0
        for i, j in enumerate(pointers):
            labels[order[i]] = order[i] if i == j else labels[order[j]]
            mass *= factors[i][j]
        symbols = {}
        worlds[tuple(symbols.setdefault(t, len(symbols)) for t in labels)] += mass
    return worlds


class Forest(unittest.TestCase):
    def close(self, x, y):
        self.assertLess(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))), 1e-10)

    def test_absolute_partition_and_marginals(self):
        model = example()
        for n in range(2, 9):
            rows = ROWS[:n]
            orders = [list(range(n)), list(reversed(range(n))), list(range(n))]
            queries = list(combinations(range(n), 2))
            pi = model.joint if n % 2 == 0 else model.independent
            merged = defaultdict(float)
            evidence = []
            for order in orders:
                masses = enumerate_worlds(model, pi, rows, order)
                total = math.fsum(masses.values())
                evidence.append(total)
                log_b, w = f.relative(model, tuple(rows[i] for i in order), pi)
                denom = n + w.sum(axis=1)
                self.close(
                    log_b + math.fsum(np.log(denom / (n + np.arange(n)))),
                    math.log(total),
                )
                check = []
                for z, m in masses.items():
                    merged[z] += m
                    labels = [z[i] for i in order]
                    probability = 1.0
                    for i, t in enumerate(labels):
                        choices = [w[i, j] for j in range(i) if labels[j] == t]
                        probability *= (sum(choices) if choices else n) / denom[i]
                    self.close(probability, m / total)
                    check.append(probability)
                self.close(math.fsum(check), 1)
            if n == 8:
                self.assertEqual(len(merged), 4140)
                self.assertGreater(abs(math.log(evidence[0] / evidence[1])), 1e-5)
            (p, c), info = f.solve(model, rows, orders, queries, pi)
            self.close(info["log_evidence"], math.log(sum(evidence) / len(orders)))
            self.close(info["max_weight"], max(evidence) / sum(evidence))
            for same, values in ((True, p), (False, c)):
                actual = [
                    math.fsum(m for z, m in merged.items() if (z[i] == z[j]) == same)
                    / sum(evidence)
                    for i, j in queries
                ]
                self.close(values, actual)
            restricted = [q for q in queries if q[0] % 2 != q[1] % 2]
            subset, _ = f.solve(model, rows, orders, restricted, pi)
            self.close(subset[0], p[[queries.index(q) for q in restricted]])

    def test_observation_normalization(self):
        model = example()
        for mask in ((True, True), (True, False), (False, True), (False, False)):
            values = list(product(*(VALUES if active else [None] for active in mask)))
            for pi in (model.joint, model.independent):
                total = []
                for rows in product(values, repeat=2):
                    log_b, w = f.relative(model, rows, pi)
                    total.append(math.exp(log_b) * (2 + w[1, 0]) / 3)
                self.close(math.fsum(total), 1)

    def test_reference_and_controls(self):
        model = f.fit(training())
        self.assertEqual(model.complete, 2)
        self.close(model.joint.sum(axis=0), model.independent.sum(axis=0))
        self.close(model.joint.sum(axis=1), model.independent.sum(axis=1))
        self.assertGreater(float(np.max(abs(model.joint - model.independent))), 1e-5)
        self.close(model.base[0].mass("", 12), (1 + 1 / 1112065) / 8)
        self.assertGreater(model.base[0].mass("𐤀" * 12, 12), 0)
        self.assertLess(model.base[0].mass("abc", 12), model.base[0].mass("abc", 3))
        rows = f.project(roster(ROWS + (("𐤀" * 13, None),)))
        self.assertEqual(rows[-1], ("𐤀" * 12, None))
        n = len(rows)
        pi = np.zeros((3, 3))
        pi[0, 0] = 1
        orders = f.orders(n)
        self.assertEqual(len(orders), 100)
        self.assertEqual(orders, f.orders(n))
        (p, c), info = f.solve(model, rows, orders, list(combinations(range(n), 2)), pi)
        self.close(p, 1 / (1 + n))
        self.close(c, n / (1 + n))
        self.close(info["effective_orders"], 100)
        self.close(info["max_range"], 0)
        self.close(info["log_evidence"], f.relative(model, rows, pi)[0])

    def test_first_present_after_absence_uses_unmodified_base(self):
        for strength in (1 / 130817, 1 / 100003, 1 / 50021):
            model = replace(example(), strength=(strength, strength))
            log_b, _ = f.relative(model, ((None, None), ("λ", "abc")), model.joint)
            self.assertLess(abs(log_b - math.log(0.4 * 0.1)), 1e-14)

    def test_strength_counts_only_observed_admissible_negatives(self):
        # The second field is present on only one negative cross-source pair.
        rows = roster((("abc", ""), ("abc", ""), ("abc", None), ("other", "")))
        model = f.fit(Population(rows, frozenset({(0, 1)}), "cross_source", "toy"))
        self.assertEqual(model.complete, 1)
        self.assertEqual(model.strength, (3 / 2, 1 / 2))
        self.close(model.joint[2, 2], 0.2)
        design = [[0, 1, 2, 3]]
        for queries in ([], [(0, 1), (0, 1)], [(0, 4)], [(1, 0)], [(1, 1)]):
            with self.assertRaises(ValueError):
                f.solve(model, f.project(rows), design, queries, model.joint)

    def test_refusals(self):
        m = example()
        for orders in ([], [[0, 0]], [[1, 2]], [[0]], [[False, True]], [[0, 1]] * 101):
            with self.assertRaises(ValueError):
                f.solve(m, ROWS[:2], orders, [(0, 1)], m.joint)
        for fields in (("x",), ("a", "b", "c"), (1, None), ("\ud800", "")):
            with self.assertRaises(ValueError):
                f.project(roster((fields, fields)))
        with self.assertRaises(ValueError):
            f.project(roster(ROWS * 65))
        with self.assertRaises(ValueError):
            f.fit(replace(training(), annotation=frozenset({(1, 2)})))
        for pi in (m.joint * 2, m.joint * np.nan, np.zeros((2, 2))):
            with self.assertRaises(ValueError):
                f.solve(m, ROWS[:2], [[0, 1]], [(0, 1)], pi)
        for values in ([0.0, -1000.0], [0.0, math.nan], [0.0, math.inf]):
            with self.assertRaises(ArithmeticError):
                f.posterior_weights(values)
