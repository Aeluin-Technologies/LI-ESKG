"""Small T3 controls independent of the 1,000 measurement fits."""

import json
import unittest

import licorne
import numpy as np
from scipy.special import betaincinv

from . import truth_recovery as t3


class InstrumentRecovery(unittest.TestCase):
    def test_isolation_and_replay(self) -> None:
        case = t3.simulate(12)
        self.assertEqual(case, t3.simulate(12))
        self.assertNotEqual(case, t3.simulate(13))
        data = json.loads(t3.request(case.counts))
        self.assertEqual(set(data), {"prior", "group"})
        self.assertEqual([p["weight"] for p in data["prior"]], [0.6, 0.4])
        self.assertEqual(data["group"][4]["evidence"], {"kind": "reports_only"})
        self.assertEqual(len(data["group"]), 5)
        for i, k in enumerate([64, 160, 400, 0]):
            evidence = data["group"][i]["evidence"]
            self.assertEqual(evidence["members"], k)
            self.assertEqual(evidence["nonmembers"], k)
            self.assertLessEqual(evidence["omitted"], evidence["detected"])
            self.assertLessEqual(evidence["introduced"], evidence["rejected"])
        with self.assertRaises(ValueError):
            t3.simulate(1000)

    def test_zero_downstream_trials_and_analytic_agreement(self) -> None:
        counts = (
            (64, 0, 0, 64, 61, 1),
            (160, 120, 0, 160, 0, 0),
            (400, 315, 14, 400, 372, 5),
        )
        raw = licorne.general_truth_calibrate_v1(t3.request(counts))
        fit = t3.decode(raw, counts)
        self.assertEqual(
            fit.statuses, {"no_trials": 6, "unidentified": 4, "audited": 10}
        )
        self.assertEqual(len(fit.means), 10)
        values = t3.verify([counts], [fit])
        self.assertEqual(len(values.lower), 10)
        self.assertLess(max(values.errors.values()), 1e-10)
        self.assertTrue(np.all(values.lower < values.upper))

    def test_invalid_result_never_scores(self) -> None:
        counts = t3.simulate(0).counts
        text = licorne.general_truth_calibrate_v1(t3.request(counts))
        valid = json.loads(text)
        for patch in (
            {"abstain": False},
            {"publishable": True},
            {"origin": "v1"},
            {"extra": None},
            {"weights": [1.0, 0.0]},
            {"strata": []},
            {"weights": [True, 0.1]},
        ):
            with self.assertRaises(ValueError):
                t3.decode(json.dumps(valid | patch), counts)
        for source, patch in (
            (0, {"trials": False}),
            (0, {"variance": 0.0}),
            (3, {"mean": 0.2}),
            (4, {"trials": 0}),
        ):
            data = json.loads(text)
            data["strata"][source][0].update(patch)
            with self.assertRaises(ValueError):
                t3.decode(json.dumps(data), counts)
        for raw in (" " * 16384 + text, '{"origin":"v1",' + text[1:]):
            with self.assertRaises(ValueError):
                t3.decode(raw, counts)

    def test_inverse_mixture_tails_and_bias_scales(self) -> None:
        shape = np.array([[2.0, 2.0], [30.0, 30.0]])
        weights = np.array([[0.25, 0.75], [0.6, 0.4]])
        for upper in (False, True):
            bound = t3.endpoint(shape, shape + 1, weights, upper)
            np.testing.assert_allclose(
                bound,
                betaincinv(shape[:, 0], shape[:, 0] + 1, 0.975 if upper else 0.025),
                atol=1e-12,
                rtol=0.0,
            )
        self.assertIsNone(t3.standardized(0.02, np.ones(10)))
        sample = np.array([0.1, 0.2, 0.3])
        self.assertAlmostEqual(t3.standardized(-0.02, sample), 0.2)

    def test_a_missing_scale_vetoes_both_denominator_screen(self) -> None:
        row = {"bias_m4": 0.07, "bias_paired": 0.05, "coverage_pass": True}
        rates = [row.copy() for _ in range(12)]
        self.assertEqual(t3._screen(rates)["status"], "passed")
        rates[3]["coverage_pass"] = False
        self.assertEqual(t3._screen(rates)["status"], "failed")
        rates[3]["bias_paired"] = None
        self.assertEqual(t3._screen(rates)["status"], "indeterminate")
        with self.assertRaises(ArithmeticError):
            t3._screen(rates[:-1])

    def test_opportunities_are_nested_and_fixed(self) -> None:
        remainder = t3.simulate(1).counts[1:]
        for row in (
            (64, 1, 2, 64, 1, 1),
            (64, 1, 1, 64, 1, 2),
            (64, 65, 1, 64, 1, 1),
            (64, 1, 1, 64, 65, 1),
            (32, 1, 1, 32, 1, 1),
            (64, True, 0, 64, 1, 1),
        ):
            with self.assertRaises(ValueError):
                t3.request((row, *remainder))
