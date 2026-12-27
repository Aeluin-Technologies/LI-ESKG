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
    def strict(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(np.isfinite(actual).all() and np.isfinite(expected).all())
        self.assertLess(float(np.max(np.abs(actual - expected))), 1e-10)

    def test_continuous_rejection_stream(self):
        hits = np.array([1597, 1516, 1454, 1425, 1473])
        counts = [(h.N, int(k)) for k in hits]

        def generator():
            return h.stream(20, 5, h.Study.H2)

        samples, first, blocks = h.batch(counts, generator(), h.Study.H2)
        self.assertGreater(blocks, 1)
        self.assertIsNotNone(samples)
        rng = generator()
        proposals = rng.beta(hits + 1, 1 + h.N - hits, size=(2 * blocks * h.KEEP, 5))
        valid = [h.inverse(block) for block in np.split(proposals, blocks)]
        self.assertEqual(first, len(valid[0]))
        self.assertLess(sum(map(len, valid[:-1])), h.KEEP)
        np.testing.assert_array_equal(samples, np.concatenate(valid)[: h.KEEP])
        self.assertEqual(
            h.batch([(h.N, 0)] * 5, generator(), h.Study.H2), (None, 0, 16)
        )
        self.assertEqual(h.batch([(h.N, 0)] * 5, generator(), h.Study.H1), (None, 0, 1))
        for purpose in range(8):
            for study, root in ((h.Study.H1, 20261230), (h.Study.H2, 20261231)):
                target = np.random.default_rng(
                    np.random.SeedSequence([root, 20, purpose])
                )
                np.testing.assert_array_equal(
                    h.stream(20, purpose, study).random(8), target.random(8)
                )

    def test_cells_and_aggregate_law(self):
        for theta in (h.TRUTH, np.array([0.3, 0.65, 0.47, 0.24, 0.81]), h.ALIAS):
            expected = direct(theta)
            actual = h.table(theta[None, :])[0]
            self.assertLess(abs(math.fsum(actual) - 1), 1e-10)
            self.strict(actual, expected)
            p = h.agreement(theta)
            self.strict(h.inverse(p[None, :]), theta[None, :])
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
            self.strict(rates[0], np.full(4, 0.5))
            self.strict(rates[1], expected.reshape(4, 4).sum(axis=1))
            self.strict(rates[2], expected.reshape(4, 4).sum(axis=0))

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
            self.strict(result, scores / scores.sum())
            if a == b or c == d:
                self.strict(result, np.full(2, 0.5))

    def test_nonidentification_and_refusals(self):
        self.assertNotEqual(h.TRUTH[0], h.ALIAS[0])
        self.strict(
            h.agreement(h.TRUTH)[[0, 3, 4]],
            h.agreement(h.ALIAS)[[0, 3, 4]],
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
