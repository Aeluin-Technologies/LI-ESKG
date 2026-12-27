"""X2 paired differences, distinct tie strata and direct scoring."""

import unittest

import numpy as np

from . import sample_risk_study as study
from .subset_study import design


class Comparisons(unittest.TestCase):
    def test_seed_prefix_and_identical_design(self):
        for i in range(5):
            data, truth, _ = study.fresh(i)
            old = design(i)[0]
            self.assertNotEqual(data["budget"]["seed"], old["budget"]["seed"])
            self.assertEqual(len(truth), 66)
            self.assertEqual(data["selection"], old["selection"])
            self.assertEqual(
                data["projection"]["scenarios"], old["projection"]["scenarios"]
            )

    def test_direct_costs(self):
        draws = np.array([[0, 0], [0, 1], [0, 0]])
        np.testing.assert_allclose(study.direct(draws, (0, 0)), [1 / 3, 2 / 3, 1 / 3])
        np.testing.assert_allclose(study.direct(draws, (0, 1)), [2 / 3, 2 / 3, 2 / 3])

    def test_unique_global_member_rules_out_restricted_tie(self):
        action = (0, 0)
        arm = {
            "draws": [list(action)],
            "search": {action},
            "choices": dict.fromkeys(study.LOSSES),
            "global": dict.fromkeys(study.LOSSES, action),
            "sample_risks": dict.fromkeys(study.LOSSES, 0.0),
            "optima": [0.0] * 3,
            "diagnostic": {},
        }
        with self.assertRaisesRegex(ArithmeticError, "inconsistent unique solutions"):
            study.compare(arm, {action: [0.0] * 3}, [0.0] * 3)

    def test_tied_arms_and_paired_regret(self):
        rows = [
            study.pair(0.1, 0.2, r, g, -0.01, True)
            for r, g in [
                (None, None),
                (None, 0.15),
                (0.3, None),
                (0.21, 0.22),
                (0.23, 0.12),
                (0.25, 0.25),
            ]
        ]
        report = study.summarize(rows, np.ones((2000, 6)))
        self.assertEqual(
            report["strata"],
            {"both_tied": 1, "restricted_tied": 1, "global_tied": 1, "unique": 3},
        )
        self.assertEqual(report["outcomes"], {"better": 1, "worse": 1, "equal": 1})
        self.assertEqual(report["restricted_unique"]["n"], 4)
        self.assertEqual(report["global_unique"]["n"], 4)
        self.assertEqual(report["exact_difference"]["n"], 3)
        self.assertAlmostEqual(report["exact_difference"]["mean"], -0.1 / 3)
        self.assertEqual(report["outside"], 3)
        self.assertEqual(report["missed"], 6)
        for args in [
            (0.01, 0.3, 0.2, 0.1, 0.0, True),
            (0.1, 0.2, 0.3, 0.15, 0.01, True),
            (0.1, 0.2, 0.3, 0.01, -0.01, True),
        ]:
            with self.assertRaises(ArithmeticError):
                study.pair(*args)
