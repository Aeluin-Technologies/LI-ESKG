"""Reindexing, seed pairing, work counts and private reporting for T2."""

import unittest
from itertools import combinations

import numpy as np

from . import truth_comparison as t2
from . import truth_methods as t1
from .methods import request


class Comparison(unittest.TestCase):
    def test_inverse_recanonicalization_preserves_every_event(self) -> None:
        pairs = list(combinations(range(8), 2))
        scenarios = request(8)["scenarios"]
        natural = t1._support(scenarios, pairs, 8)
        shuffled, back = t2.reordered(natural, scenarios, (3, 6, 2, 7, 5, 0, 1, 4))
        self.assertEqual(len(set(back)), 4140)
        np.testing.assert_allclose(
            t1._normalize(shuffled.joint),
            t1._normalize(natural.joint)[:, back],
            rtol=0.0,
            atol=1e-12,
        )
        i, j = pairs[0]
        self.assertTrue(
            np.array_equal(
                natural.worlds[back, 3] == natural.worlds[back, 6],
                shuffled.worlds[:, i] == shuffled.worlds[:, j],
            )
        )
        with self.assertRaises(ValueError):
            t2.reordered(natural, scenarios, (0, 1, 2, 3, 4, 5, 6, 0))

    def test_replay_and_accounting(self) -> None:
        first = list(t2.design())
        self.assertEqual(len(first), 24)
        self.assertEqual(len(t2.RING), 8)
        self.assertEqual(len(t2.KERNELS), 6)
        for k, ((child, order), (repeat, again)) in enumerate(
            zip(first, t2.design(), strict=True)
        ):
            self.assertEqual(order, again)
            self.assertEqual(tuple(sorted(order)), tuple(range(8)))
            self.assertEqual(child.spawn_key, (k,))
            np.testing.assert_equal(
                np.random.default_rng(child).random(16),
                np.random.default_rng(repeat).random(16),
            )
        self.assertEqual(
            t2.budget()["chains"] * t2.budget()["draws"] * len(t2.KERNELS), 24576
        )
        self.assertEqual(t2.budget()["seed"], 20270111)

    def test_paired_contrasts(self) -> None:
        rows = [{"loss": float(k)} for k in range(24)]
        changed = [{"loss": float(k + 1)} for k in range(24)]
        contrast = t2.paired(rows, changed)["loss"]
        self.assertEqual(contrast["mean"], 1.0)
        self.assertEqual(contrast["sd"], 0.0)
        self.assertEqual(contrast["interval95"], [1.0, 1.0])
        with self.assertRaises(ValueError):
            t2.paired(rows, changed[:-1])
        with self.assertRaises(ValueError):
            t2.paired(rows[:-1], changed[:-1])

    def test_output_limits(self) -> None:
        with self.assertRaises(ValueError):
            t2.line({"x": "z" * (256 << 10)})
        with self.assertRaises(ValueError):
            t2.line({"x": float("inf")})
