"""F3 disjoint inputs, neutral predictions and arithmetic boundaries."""

import json
import math
import unittest
from itertools import combinations
from unittest.mock import patch

import licorne
import numpy as np

from . import fitted_copy as fc
from . import fitted_frames as ff
from .sources import Population, Row
from .splits import InsufficientFrame, UnverifiedGroups, closed_groups
from .test_fitted_copy import sample


def groups(n: int) -> Population:
    return Population(
        tuple(Row(i, i % 2, ("one", "two")) for i in range(n)),
        frozenset((i, i + 1) for i in range(0, n - 1, 2)),
        "cross_source",
        "fixture",
    )


class FrameTests(unittest.TestCase):
    def test_disjoint(self):
        full = groups(20)
        a, t = ff.folds(full)
        self.assertEqual(ff.folds(full), (a, t))
        for p in (a, t):
            self.assertEqual(len(p.annotation), 5)
            self.assertEqual(
                sorted(r.key for r in p.records), [r.key for r in p.records]
            )
        self.assertEqual(set(a.records) | set(t.records), set(full.records))
        self.assertFalse(set(a.records) & set(t.records))
        new = ff.additional(groups(600), a, t)
        self.assertEqual(len(new.records), 512)
        self.assertEqual(len(set(closed_groups(new))), 256)
        self.assertFalse(set(new.records) & set(full.records))
        self.assertEqual(new, ff.additional(groups(600), a, t))
        with self.assertRaises(ValueError):
            ff.additional(groups(600), a, a)
        with self.assertRaises(InsufficientFrame):
            ff.additional(full, a, t)

    def test_invalid_closure_and_support(self):
        p = groups(8)
        bad = Population(p.records, p.annotation | {(0, 3)}, p.universe, p.pin)
        with self.assertRaises(UnverifiedGroups):
            ff.folds(bad)
        with self.assertRaises(InsufficientFrame):
            ff.folds(groups(2))
        with self.assertRaises(InsufficientFrame):
            ff.folds(Population(p.records, frozenset(), p.universe, p.pin))
        with self.assertRaises(ValueError):
            ff.folds(groups(514))


class GridTests(unittest.TestCase):
    def test_neutral(self):
        data = sample() | {"rows": [[None, None]] * 4}
        queries = list(combinations(range(5), 2))
        study = fc.compute(
            data,
            [0, 1, 0, 0],
            data | {"rows": [[None, None]] * 5},
            queries,
            [[0, 1, 2, 3]],
            [[4, 2, 1, 3, 0]] * 3,
        )
        for (_, lam), cell in zip(fc.GRID, study.cells, strict=True):
            theta = 4 * lam
            self.assertAlmostEqual(
                math.exp(cell.train),
                theta**2 * 2 / math.prod(theta + i for i in range(4)),
            )
            self.assertAlmostEqual(cell.predict, 0.0)
            np.testing.assert_allclose(
                cell.tails[0], 1 / (5 * lam + 1), atol=1e-12, rtol=0.0
            )
        np.testing.assert_allclose(
            study.arms["fixed"].tails[0], 1 / 6, atol=1e-12, rtol=0.0
        )
        for arm in study.arms.values():
            np.testing.assert_allclose(arm.fit, arm.posterior, atol=1e-12, rtol=0.0)

    def test_log_space_revival(self):
        audit = fc.Loss()
        logt = np.array([0.0, -1800.0])
        p, _ = fc.normalize(logt, audit)
        self.assertEqual(list(p), [1.0, 0.0])
        q, _ = fc.normalize(logt + np.array([-1800.0, 0.0]), audit)
        self.assertEqual(list(q), [0.5, 0.5])
        self.assertEqual(audit.weights, 1)
        out = audit.weighted(math.exp(-699), np.array([0.5, 1e-90, 0.0]))
        self.assertGreater(out[0], 0.0)
        self.assertEqual(audit.products, 1)
        for logs in ([], [np.nan], [0.0, np.inf]):
            with self.assertRaises(ArithmeticError):
                fc.normalize(np.array(logs), audit)

    def test_shapes_and_provenance(self):
        data = sample()
        req = data | {"strength": "half"}
        raw = json.loads(licorne.general_token_strength_v1(json.dumps(req)))
        for k, bad in (
            ("strength", "unit"),
            ("origin", "private_token_v1"),
            ("work", 0),
            ("bytes", 1),
            ("abstain", 1),
            ("publishable", 0),
            ("ratios", [1]),
            ("log_root", 1),
            ("linked", 1),
        ):
            with (
                patch.object(
                    licorne,
                    "general_token_strength_v1",
                    return_value=json.dumps(raw | {k: bad}),
                ),
                self.assertRaises(ValueError),
            ):
                fc.channel(data, "half")
        d = [list(range(4))]
        for labels, design, pairs in (
            ([0, 2, 1, 1], d, [(0, 1)]),
            ([0] * 3, d, [(0, 1)]),
            ([0] * 4, d, [(0, 1)] * 2),
            ([0] * 4, d, [(0, 4)]),
            ([0] * 4, [[0, 0, 1, 2]], [(0, 1)]),
            ([0] * 4, d * 101, [(0, 1)]),
        ):
            with self.assertRaises(ValueError):
                fc.compute(data, labels, data, pairs, design, d)
        with self.assertRaises(ValueError):
            fc.compute(data, [0] * 4, data | {"design": "All"}, [(0, 1)], d, d)
