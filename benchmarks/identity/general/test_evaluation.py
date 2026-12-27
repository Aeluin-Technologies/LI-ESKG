"""Checks on metric denominators, degeneracy and paired comparisons."""

import unittest

from general.evaluation import bootstrap, noninferiority, partition, scores


class Evaluation(unittest.TestCase):
    def test_quality(self):
        perfect = partition([3, 3, 7], [1, 1, 2])
        for k in ("pair", "b3", "ceafe", "lea"):
            self.assertEqual(perfect[k], (1.0, 1.0, 1.0))
        self.assertEqual(perfect["blanc"], 1.0)
        self.assertEqual(perfect["vi"], 0)
        self.assertEqual(partition([3, 3, 7], [0, 1, 2])["false_split_rate"], 1)
        self.assertIsNone(partition([3, 3, 7], [0, 1, 2])["false_merge_rate"])
        with self.assertRaises(ValueError):
            partition([3, 3], [0, -1])

    def test_rounded_large_tail_is_not_certainty(self):
        for p, q in (([1.0, 1e-40], [1e-40, 1.0]), ([1e-40, 1.0], [1.0, 1e-40])):
            result = scores([True, False], p, q)
            self.assertEqual(result["risk_coverage"][-1][1], 0.0)
        exact = scores([True, False], [1.0, 0.0], [0.0, 1.0])
        self.assertEqual(exact["risk_coverage"][-1][1], 1.0)

    def test_loss(self):
        self.assertEqual(scores([True, False], [0, 1], [1, 0])["log_loss"], "infinite")
        self.assertIsNone(scores([True, False], [0.8, 0.2], [0.2, 0.8])["slope"])
        self.assertIsNone(scores([True, True], [0.8, 0.2], [0.2, 0.8])["slope"])
        with self.assertRaises(ValueError):
            scores([True], [0.2], [0.2])
        with self.assertRaises(ValueError):
            scores([True, False], [0.2], [0.8])
        y = [True, False, False, True, True, False]
        p = [1 / 3] * 3 + [2 / 3] * 3
        self.assertAlmostEqual(scores(y, p, p[::-1])["slope"], 1.0)

    def test_reference(self):
        from general.evaluation import intervals

        with_impossible = bootstrap(
            [0, 0, 1],
            [(0, 1), (0, 2), (1, 2)],
            [1, 0, 0],
            {"v2": ([0.0] * 3, [1.0] * 3)},
        )
        self.assertIsNone(intervals(with_impossible)["v2"]["log_loss"]["interval"])
        draws = bootstrap(
            [0, 0, 1],
            [(0, 1), (0, 2), (1, 2)],
            [1, 0, 0],
            {"v2": ([0.3] * 3, [0.7] * 3)},
        )
        self.assertIn("v2", draws)
        self.assertFalse(noninferiority({})["passed"])
        with self.assertRaises(ValueError):
            bootstrap([0, 0, 1], [(0, 1)], [1], {"v2": ([], [])})

    def test_risk_bound(self):
        from general.evaluation import risk_bound

        self.assertIsNone(risk_bound(0, 10000, independent=False))
        self.assertGreater(risk_bound(0, 597, independent=True), 0.005)
        self.assertLessEqual(risk_bound(0, 598, independent=True), 0.005)
        self.assertIsNone(risk_bound(0, 0, independent=True))

    def test_simultaneous_bounds(self):
        import numpy as np

        samples = np.random.default_rng(99).uniform(0.9, 1.1, (2001, 2))
        samples[0] = 1.0
        controls = {
            "v1": samples,
            "splink": samples,
            "prevalence": samples,
            "v2": samples * 0.8,
        }
        domains = {str(i): [controls] for i in range(4)}
        self.assertTrue(noninferiority(domains)["passed"])
        self.assertFalse(
            noninferiority(domains | {"other": [controls | {"v2": samples * 1.1}]})[
                "passed"
            ]
        )

    def test_select_whole_actions_and_exclude_ties(self):
        from general.evaluation import action_curve, partition

        a = partition([0, 0, 1], [0, 1, 1])
        self.assertEqual(a["contamination"], 0.5)
        self.assertEqual(a["fragmentation"], 0.5)
        curve = action_curve(
            [(0.0, None), (0.05, a), (0.20, partition([1, 1], [1, 1]))]
        )
        self.assertIsNone(curve[0]["realized_binder"])
        self.assertAlmostEqual(curve[-1]["coverage"], 2 / 3)
        self.assertAlmostEqual(curve[-1]["realized_binder"], 1 / 3)
        self.assertEqual(curve[-1]["any_false_merge"], 0.5)
