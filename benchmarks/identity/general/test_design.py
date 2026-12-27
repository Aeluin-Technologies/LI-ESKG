"""Falsification cases for the simulator-only D1 constraint."""

import unittest
from dataclasses import replace

import numpy as np

from .design import bijections, compare
from .simulation import generate


class DesignStudy(unittest.TestCase):
    def test_isolated_stream(self):
        for k in (2, 6):
            extra = generate(k, 999, "exact", "design_test")
            self.assertEqual(extra, generate(k, 999, "exact", "design_test"))
            self.assertNotEqual(generate(k, 0), generate(k, 0, "exact", "design_test"))
        for args in (
            (1, 0, "exact", "design_test"),
            (6, 0, "panel", "design_test"),
            (6, 1000, "exact", "design_test"),
            (6, 100, "exact", "test"),
        ):
            with self.assertRaises(ValueError):
                generate(*args)

    def test_all_missing(self):
        for k in (2, 6):
            pop = generate(k, 0, "exact", "design_test")
            data = replace(
                pop,
                rows=tuple(replace(r, fields=(None,) * 3) for r in pop.rows),
                truth=(),
                gold=(),
            )
            tails, cross, error = compare(data)
            self.assertLess(error, 1e-10)
            self.assertEqual(int(cross.sum()), 16)
            for name, (p, q) in tails.items():
                if name.startswith("matched"):
                    np.testing.assert_array_equal(q[~cross], 1.0)
                target = (
                    np.where(cross, 0.25, 0.0) if name.startswith("matched") else 1 / 9
                )
                np.testing.assert_allclose(p, target, rtol=0, atol=1e-10)
                np.testing.assert_allclose(q, 1 - target, rtol=0, atol=1e-10)
        with self.assertRaises(ValueError):
            bijections((0,) * 8)

    def test_observation_only(self):
        for k in (2, 6):
            pop = generate(k, 3, "exact", "design_test")
            original, _, _ = compare(pop)
            changed, _, _ = compare(
                replace(
                    pop,
                    gold=(),
                    truth=(),
                    rows=tuple(replace(r, key="unused") for r in pop.rows),
                )
            )
            for key, tail in original.items():
                np.testing.assert_equal(tail, changed[key])
            with self.assertRaises(ValueError):
                compare(generate(k, 0))
