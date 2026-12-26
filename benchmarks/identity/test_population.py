"""Independent finite checks for the full-population comparison."""

import math
import unittest

import numpy as np
from compare_priors import geometric
from exchangeable import support
from ordered import ABSENT
from population import (
    calibrate,
    energies,
    geometric_rate,
    models,
    pair_rate,
    split_rhat,
)


class PopulationChecks(unittest.TestCase):
    def test_shared_attraction_is_bounded_and_permutation_equivariant(self) -> None:
        graph = {(0, 1): (0, 0, 1), (0, 2): (0, 0, 2), (1, 2): (1, 0, 0)}
        weights = {(0, 0, 1): 6.0, (0, 0, 2): 3.0, (1, 0, 0): -2.0}
        self.assertEqual(
            energies(graph, weights, None), [(0, 1, 6.0), (0, 2, 3.0), (1, 2, -2.0)]
        )
        self.assertEqual(
            energies(graph, weights, 6.0), [(0, 1, 4.0), (0, 2, 2.0), (1, 2, -2.0)]
        )
        permuted = {(2 - j, 2 - i): v for (i, j), v in graph.items()}
        self.assertEqual(
            energies(permuted, weights, 6.0), [(0, 1, -2.0), (0, 2, 2.0), (1, 2, 4.0)]
        )

    def test_odds_budget_never_invents_or_amplifies_attraction(self) -> None:
        graph = {
            (0, 1): (1, 0, 0),
            (0, 2): (2, 0, 0),
            (0, 3): (3, 0, 0),
            (3, 4): (1, 0, 0),
        }
        weights = {(1, 0, 0): 6.0, (2, 0, 0): 1.0, (3, 0, 0): -4.0}
        edges = energies(graph, weights, 5.0, True)
        self.assertAlmostEqual(edges[0][2] + edges[1][2], 5.0)
        self.assertGreater(edges[0][2], 4.9)
        self.assertEqual(edges[2][2], -4.0)
        self.assertAlmostEqual(edges[3][2], 5.0)

    def test_ambiguous_evidence_profile_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            energies({}, {}, None, True)

    def test_composition_formula_matches_every_world(self) -> None:
        for n in range(2, 7):
            worlds = support(n)
            joined = worlds[:, 0] == worlds[:, 1]
            for poisson in (False, True):
                for ppm in (1, 200_000, 700_000, 999_999):
                    law = geometric(worlds, ppm, poisson)
                    self.assertAlmostEqual(
                        geometric_rate(n, ppm, poisson), float(law @ joined)
                    )

    def test_match_train_then_resize_without_refitting(self) -> None:
        for n, positive in [(267, 46), (310, 19), (360, 360), (360, 180)]:
            rate = positive / math.comb(n, 2)
            specs = models(n, rate)
            self.assertEqual(len(specs), 5)
            for name, spec in specs.items():
                self.assertAlmostEqual(pair_rate(n, spec), rate, delta=1e-7)
                change = pair_rate(n, spec) - pair_rate(504, spec)
                if name in {"dp", "py"}:
                    self.assertEqual(change, 0)
                else:
                    self.assertGreater(change, 0)

    def test_unmeasured_pairs_are_counted_including_a_true_link(self) -> None:
        code = (1, 0, 0)
        base, weights = calibrate(4, frozenset({(0, 1), (2, 3)}), {(0, 1): code})
        self.assertAlmostEqual(base, 1 / 3)
        self.assertAlmostEqual(weights[ABSENT], math.log((1 + 2 / 3) / (4 + 4 / 3) * 2))
        self.assertAlmostEqual(weights[code], math.log((1 + 2 / 3) / (4 / 3) * 2))

    def test_distinct_stationary_summaries_do_not_certify_mixing(self) -> None:
        self.assertIsNone(split_rhat(np.ones((4, 64))))
        x = np.tile([0.0, 1.0], (4, 32))
        x[0, :] += 20
        self.assertGreater(split_rhat(x) or 0, 2)
