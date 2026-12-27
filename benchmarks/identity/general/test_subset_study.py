"""X1 design tests. Choosing an action never authorizes publication."""

import unittest

import numpy as np

from . import subset_study as study


class Experiment(unittest.TestCase):
    def test_population_and_seed_isolation(self):
        for i in range(5):
            data, truth, index = study.design(i)
            self.assertEqual(study.design(i), (data, truth, index))
            self.assertNotEqual(data, study.design(i + 1)[0])
            self.assertEqual(len(data["queries"]), 66)
            self.assertEqual(len(truth), 66)
            self.assertIn(index, range(4))
            self.assertEqual(
                set(data), {"selection", "projection", "guides", "queries", "budget"}
            )
            self.assertEqual(len(data["projection"]["observations"]["rows"]), 12)
            self.assertEqual(len(data["projection"]["states"]), 16)
            self.assertEqual(len(data["projection"]["scenarios"]), 4)
            self.assertEqual(data["selection"]["prior"]["lambda_ppm"], 250000)
            self.assertEqual(
                (
                    data["budget"]["chains"],
                    data["budget"]["burn"],
                    data["budget"]["draws"],
                ),
                (4, 512, 1024),
            )
        for i in (-1, 100):
            with self.assertRaises(ValueError):
                study.design(i)

    def test_search_deduplicates_and_preserves_endpoints(self):
        worlds = [[0] + [(i >> b) & 1 for b in range(11)] for i in range(4096)]
        candidates = study.candidates(worlds)
        self.assertIn((0,) * 12, candidates)
        self.assertIn(tuple(range(12)), candidates)
        self.assertEqual(
            candidates, {tuple(worlds[65 * i]) for i in range(64)} | {tuple(range(12))}
        )
        self.assertEqual(len(study.candidates([[0] * 12] * 4096)), 2)
        with self.assertRaises(ValueError):
            study.candidates([])

    def test_decision_search_selection_and_tie(self):
        self.assertEqual(study.regret(1.0, 2.0, 5.0), (1.0, 3.0, 4.0))
        self.assertEqual(study.regret(1.0, 2.0, None), (1.0, None, None))
        self.assertEqual(
            study.regret(1.0, 1.0 - 1e-14, 1.0), (0.0, 1.0 - (1.0 - 1e-14), 0.0)
        )
        for triple in [(2.0, 1.0, 3.0), (1.0, 2.0, 1.0), (1.0, 2.0, float("nan"))]:
            with self.assertRaises(ArithmeticError):
                study.regret(*triple)

    def test_conditional_bootstrap_does_not_impute_ties(self):
        counts = np.array([[2, 0], [0, 2], [1, 1]] * 700)[:2000]
        all_rows = study.interval([1.0, 2.0], counts)
        self.assertEqual(all_rows["mean"], 1.5)
        self.assertEqual(all_rows["interval"], [1.0, 2.0])
        few = study.interval([None, 3.0], counts)
        self.assertEqual(few["mean"], 3.0)
        self.assertLess(few["valid"], 1900)
        self.assertIsNone(few["interval"])
        empty = study.interval([None, None], counts)
        self.assertIsNone(empty["mean"])
        self.assertEqual(empty["valid"], 0)
        with self.assertRaises(ValueError):
            study.interval([1.0, float("nan")], counts)
