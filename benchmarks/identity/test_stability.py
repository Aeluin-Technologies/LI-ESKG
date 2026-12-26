"""Small independent oracles for the frozen robustness experiment."""

import math
import unittest
from itertools import permutations

import numpy as np
from stability import bootstrap_weights, ordered, ranking, scores


class Checks(unittest.TestCase):
    def test_unshuffle_preserves_symmetric_three_record_law(self) -> None:
        matrix = np.ones((3, 3))
        for order in permutations(range(3)):
            p, _ = ordered(matrix, np.array(order))
            np.testing.assert_allclose(p, 0.5)
        matrix[0, 1] = matrix[1, 0] = 2
        matrix[0, 2] = matrix[2, 0] = 3
        matrix[1, 2] = matrix[2, 1] = 4
        p, _ = ordered(matrix, np.arange(3))
        np.testing.assert_allclose(p, [16 / 24, 17 / 24, 18 / 24])

    def test_equal_probabilities_are_one_threshold(self) -> None:
        y = np.array([True, False, False])
        p = np.full(3, 1 / 3)
        self.assertAlmostEqual(ranking(p, y), 1 / 3)
        self.assertAlmostEqual(scores(p, y)["brier"], 2 / 9)
        self.assertAlmostEqual(
            scores(p, y)["logloss"], math.log(3) - 2 * math.log(2) / 3
        )

    def test_duplicate_entity_reweights_its_own_links_once_per_copy(self) -> None:
        a = np.array([0, 0, 1])
        w = bootstrap_weights(a, np.array([2, 3]))
        np.testing.assert_array_equal(w, [2, 6, 6])
