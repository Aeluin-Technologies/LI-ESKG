"""Cross-check two independent enumerations and refusals under Protocol M1."""

import unittest
from dataclasses import replace

import numpy as np

from .simulation import generate, projection
from .synthetic import baseline, binder, bootstrap, design, estimated, solve


class Synthetic(unittest.TestCase):
    def test_exact_controls(self) -> None:
        for i in (1, 5, 7, 8, 9, 13, 16):
            pop = generate(i, 0)
            a = baseline(pop)
            b = solve(projection(pop), len(pop.rows))
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
            self.assertEqual(
                len(design(len(pop.rows)).worlds), 203 if i == 16 else 4140
            )
            self.assertEqual(binder(a, len(pop.rows))[0], binder(b, len(pop.rows))[0])

    def test_prior_and_ties(self) -> None:
        pop = generate(1, 0)
        pop = replace(pop, rows=tuple(replace(r, fields=(None,) * 3) for r in pop.rows))
        p, q = baseline(pop)
        np.testing.assert_allclose(p, 1 / 9, rtol=0, atol=1e-12)
        np.testing.assert_allclose(q, 8 / 9, rtol=0, atol=1e-12)
        self.assertIsNone(binder((np.full(28, 0.5), np.full(28, 0.5)), 8)[0])

    def test_estimation_isolation(self) -> None:
        for k in (2, 6):
            train = generate(k, 0, "panel", "train")
            test = generate(k, 0)
            with self.assertRaises(ValueError):
                estimated(generate(k, 0, "panel", "validation"), test)
            output = estimated(train, test)
            self.assertEqual(output, estimated(train, replace(test, gold=(), truth=())))
            self.assertAlmostEqual(sum(g["weight"] for g in output["scenarios"]), 1)
            p, q = solve(output, 8)
            np.testing.assert_allclose(p + q, 1.0, rtol=0, atol=1e-12)

    def test_bootstrap_complete(self) -> None:
        with self.assertRaises(ValueError):
            bootstrap([1.0] * 99, [0.5] * 99)
        result = bootstrap([1.0] * 100, [0.5] * 100)
        self.assertEqual(result["relative_gain"], 0.5)
        self.assertEqual(result["gain_ci95"], [0.5, 0.5])
