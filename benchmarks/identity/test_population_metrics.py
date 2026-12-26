"""Small independent checks of full-roster scoring and deferral."""

import math
import unittest
from itertools import product

import numpy as np

from population_metrics import (
    decisions,
    evaluate,
    losses,
    sample_totals,
    validated_draws,
)


class Checks(unittest.TestCase):
    def test_partition_risks_include_negative_pairs_and_singletons(self) -> None:
        errors = losses((0, 0, 1, 1), (0, 1, 1, 2))
        self.assertAlmostEqual(errors["binder"], 3 / 6)
        self.assertAlmostEqual(errors["vi"], 0.75)
        self.assertAlmostEqual(errors["blanc"], 1 / 3)
        self.assertAlmostEqual(losses((0, 1), (0, 1))["blanc"], 1)
        self.assertAlmostEqual(losses((0, 1), (0, 0))["vi"], 1)

    def test_weighted_totals_count_links_to_unsampled_entities(self) -> None:
        expected = np.zeros(3)
        for a, b in product([False, True], repeat=2):
            sample = []
            if a:
                sample.append(((0, 1), 0.5))
            if b:
                sample.append(((2,), 0.25))
            total = sample_totals((0, 0, 0), sample)
            expected += np.array(total) * 0.5 * (0.25 if b else 0.75)
        np.testing.assert_allclose(expected, [1, 3, 1])
        with self.assertRaises(ValueError):
            sample_totals((0, 1), [((0,), 1), ((0, 1), 0.5)])

    def test_empirical_actions_and_map_are_distinct(self) -> None:
        draws = [[5, 5], [2, 2], [0, 1]]
        worlds, weights = validated_draws(2, draws, [-3, -3, -1])
        result = decisions((0, 0), worlds, weights, True)
        self.assertAlmostEqual(result["MAP"]["risk"], 2 / 3)
        self.assertAlmostEqual(result["Binder"]["risk"], 1 / 3)
        self.assertAlmostEqual(result["VI"]["risk"], 1 / 3)
        self.assertAlmostEqual(result["asymmetric"]["risk"], 1 / 6)
        self.assertTrue(result["Binder"]["abstain"])
        self.assertFalse(result["asymmetric"]["abstain"])
        self.assertTrue(
            decisions((0, 0), worlds, weights, False)["asymmetric"]["abstain"]
        )

    def test_tied_optima_have_no_selected_quality(self) -> None:
        worlds, weights = validated_draws(2, [[1, 0], [1, 1]], [3, 3])
        result = decisions((0, 0), worlds, weights, True)
        for name in ("MAP", "Binder", "VI"):
            self.assertEqual(result[name]["ties"], 2)
            self.assertTrue(result[name]["abstain"])
            self.assertIsNone(result[name]["before_deferral"])

    def test_population_map_does_not_break_roundoff_ties(self) -> None:
        n = 504
        truth = tuple(range(n))
        other = (0, *range(n - 1))
        result = decisions(
            truth, [truth, other], {truth: 3100.0, other: 3100.0 + 1e-10}, True
        )
        self.assertEqual(result["MAP"]["ties"], 2)
        self.assertTrue(result["MAP"]["abstain"])

    def test_invalid_inputs(self) -> None:
        for weights in ([math.inf, 1], [1, 2], [1]):
            with self.assertRaises(ValueError):
                validated_draws(2, [[0, 0], [2, 2]], weights)
        with self.assertRaises(ValueError):
            evaluate([0, 0, 1], [[0, 0, 1]], [0], np.ones(3), np.ones(3), 0.3, True)
