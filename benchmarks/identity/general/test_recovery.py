"""Independent enumeration over latent attributes, error signs and switches."""

import math
import unittest
from itertools import product

import numpy as np

from . import recovery as h


def direct(params, left=0, right=1):
    """Enumerate both sources, including unobserved redundant signs."""
    a, b, rho, eta = params[left], params[right], params[3], params[4]
    cells = dict.fromkeys(product((-1, 1), repeat=4), 0.0)
    for u, v, e, f, g, j in product((-1, 1), repeat=6):
        prior = (1 + rho * u * v) / 4
        noise = (1 + e * a) * (1 + f * a) * (1 + g * b) * (1 + j * b) / 16
        for common, shared in product((False, True), repeat=2):
            weight = (eta if common else 1 - eta) * (eta if shared else 1 - eta)
            cells[u * e, v * (e if common else f), u * g, v * (g if shared else j)] += (
                prior * noise * weight
            )
    return np.array(list(cells.values()))


class Recovery(unittest.TestCase):
    def test_cells_and_aggregate_law(self):
        for theta in (h.TRUTH, np.array([0.3, 0.65, 0.47, 0.24, 0.81]), h.ALIAS):
            expected = direct(theta)
            actual = h.table(theta[None, :])[0]
            self.assertLess(abs(math.fsum(actual) - 1), 1e-10)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
            p = h.agreement(theta)
            np.testing.assert_allclose(
                h.inverse(p[None, :]), theta[None, :], rtol=0, atol=1e-10
            )
            for i, (l, r, x, y) in enumerate(
                ((0, 1, 0, 2), (0, 2, 0, 2), (1, 2, 0, 2), (0, 1, 0, 3), (0, 1, 0, 1))
            ):
                masses = direct(theta, l, r)
                for same in (True, False):
                    total = math.fsum(
                        v
                        for signs, v in zip(
                            product((-1, 1), repeat=4), masses, strict=True
                        )
                        if (signs[x] == signs[y]) == same
                    )
                    self.assertLess(abs(total - (p[i] if same else 1 - p[i])), 1e-10)
            rates = h.marginals(actual)
            np.testing.assert_allclose(rates[0], 0.5, atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                rates[1], expected.reshape(4, 4).sum(axis=1), rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                rates[2], expected.reshape(4, 4).sum(axis=0), rtol=0, atol=1e-10
            )

    def test_shared_parameters_and_swaps(self):
        params = np.stack([h.TRUTH, np.array([0.3, 0.65, 0.47, 0.24, 0.81])])
        cells = h.table(params)
        direct_cells = np.stack([direct(t) for t in params])
        for a, b, c, d in product(range(4), repeat=4):
            scores = np.array(
                [
                    np.mean(direct_cells[:, a * 4 + c] * direct_cells[:, b * 4 + d]),
                    np.mean(direct_cells[:, a * 4 + d] * direct_cells[:, b * 4 + c]),
                ]
            )
            result = h.assign(cells, (a, b, c, d))
            np.testing.assert_allclose(
                result, scores / scores.sum(), rtol=0, atol=1e-10
            )
            if a == b or c == d:
                np.testing.assert_allclose(result, 0.5, rtol=0, atol=1e-10)

    def test_nonidentification_and_refusals(self):
        self.assertNotEqual(h.TRUTH[0], h.ALIAS[0])
        np.testing.assert_allclose(
            h.agreement(h.TRUTH)[[0, 3, 4]],
            h.agreement(h.ALIAS)[[0, 3, 4]],
            rtol=0,
            atol=1e-10,
        )
        counts = [(h.N, 1500)] * 5
        for design in (
            counts[:4],
            counts + counts,
            [(h.N, 2050)] * 5,
            [(0, 0)] * 5,
            [(h.N, True)] * 5,
            [(h.N, -1)] * 5,
        ):
            with self.assertRaises(ValueError):
                h.fit(design, h.stream(1, 5))
        with self.assertRaises(ValueError):
            h.inverse(np.full((1, 5), np.nan))
        self.assertEqual(len(h.inverse(np.full((1, 5), 0.5))), 0)
        self.assertEqual(len(h.inverse(np.array([[0.9, 0.9, 0.51, 0.51, 0.51]]))), 0)
        samples, accepted = h.fit([(h.N, 0)] * 5, h.stream(1, 5))
        self.assertIsNone(samples)
        self.assertEqual(accepted, 0)
        with self.assertRaises(ValueError):
            h.assign(np.zeros((1, 16)), (0, 0, 0, 0))
