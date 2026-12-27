"""Continuous source uncertainty and the matched discrete reference."""

import unittest

import numpy as np

from . import continuous_rates as cr


class ContinuousTest(unittest.TestCase):
    def test_matched_moments(self):
        empty = np.zeros((1, 2, 4, 4), dtype=int)
        for fit in cr.fit(empty, cr.Audit(), oracle=True):
            np.testing.assert_allclose(fit.mean, 0.5, atol=1e-13, rtol=0)
            np.testing.assert_allclose(fit.second, 5 / 16, atol=1e-13, rtol=0)
            np.testing.assert_allclose(fit.cross, 17 / 64, atol=1e-13, rtol=0)
            np.testing.assert_allclose(fit.evidence, 0, atol=1e-13, rtol=0)

    def test_admission(self):
        shape = (1, 2, 4, 4)
        counts = np.ones(shape, dtype=int)
        unequal = counts.copy()
        unequal[0, 0, 0, 0] = 0
        for bad in (
            None,
            counts.tolist(),
            unequal,
            counts[0],
            counts[:, :1],
            np.zeros_like(counts),
            -counts,
            counts.astype(bool),
            counts.astype(float),
            counts * 33,
            np.full(shape, 2**64 - 1, dtype=np.uint64),
            np.ones((1001, 2, 4, 4), dtype=int),
        ):
            with self.assertRaises(ValueError):
                cr.fit(bad, cr.Audit())

    def test_normalization_losses(self):
        audit = cr.Audit()
        values, _ = audit.normalize(np.array([0.0, 0.0, -744.44, -1000.0]), "terms")
        np.testing.assert_array_equal(values, [0.5, 0.5, 0.0, 0.0])
        self.assertEqual(audit.underflow, {"terms": 1, "terms_division": 1})
        values, _ = audit.normalize(np.array([0.0, -744.44]), "terms")
        self.assertGreater(values[1], 0.0)
        self.assertEqual(audit.underflow, {"terms": 1, "terms_division": 1})

    def test_unstable_cutoff(self):
        for x in (0.025, 0.975, 0.025 + 1e-12):
            with self.assertRaises(ArithmeticError):
                cr.check_cutoff(np.array([x]))
        cr.check_cutoff(np.array([0, 0.24, 0.45, 0.976, 1.0]))
