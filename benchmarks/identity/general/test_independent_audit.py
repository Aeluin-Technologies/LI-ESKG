"""I1 statistical checks and locked population generation."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import binom

from .independent import ARMS, design
from .independent_audit import FAMILY, audit, discrete, run


class Audit(unittest.TestCase):
    def test_population_is_reachable_without_a_label_input(self) -> None:
        seeds = set()
        for arm in ARMS:
            for index in range(100):
                req, gold, scenario = design(arm, index)
                self.assertEqual((req, gold, scenario), design(arm, index))
                self.assertEqual(len(gold), 66)
                self.assertEqual(
                    set(req), {"queries", "guides", "budget", "projection", "selection"}
                )
                self.assertTrue(set(req["guides"]).issubset(req["queries"]))
                seeds.add(req["budget"]["seed"])
        self.assertEqual(len(seeds), 200)
        self.assertEqual(FAMILY, 27000)

    def test_discrete_tails_include_the_observed_count(self) -> None:
        self.assertAlmostEqual(float(discrete(binom(3, 0.5), 0)), 0.25)
        self.assertAlmostEqual(float(discrete(binom(3, 0.5), 1)), 1.0)
        self.assertAlmostEqual(float(discrete(binom(3, 0.5), 3)), 0.25)

    def test_unavailable_does_not_yield_partial_draws(self) -> None:
        for reason, key in (
            ("independent attempts exhausted", "exhausted"),
            ("independent numerical failure", "numeric"),
        ):
            with patch(
                "general.independent_audit.simulate", side_effect=ValueError(reason)
            ) as source:
                out = run(design("dp", 0)[0], "direct")
                self.assertEqual(out["failure"], key)
                self.assertEqual(source.call_count, 1)
                self.assertNotIn("worlds", out)

    def test_unknown_refusal_stops_the_study(self) -> None:
        for reason in (
            "independent simulation cancelled",
            "invalid private simulation",
        ):
            with (
                patch(
                    "general.independent_audit.simulate", side_effect=ValueError(reason)
                ),
                self.assertRaises(ValueError),
            ):
                run(design("dp", 0)[0], "direct")

    def test_scale_budget_matches_indexed_admission(self) -> None:
        from .independent_scale import INDEXED_BUDGET

        self.assertEqual(
            INDEXED_BUDGET,
            {
                "work": 10**11,
                "bytes": 536870912,
                "chains": 4,
                "draws": 1024,
                "burn": 512,
                "seed": 20261227,
            },
        )

    def test_inconsistent_counts_or_bias_are_detected(self) -> None:
        raw = {"attempts": 4096, "log_bound": 0.0, "scenarios": [0] * 4096}
        truth = {
            "scenarios": [0.5, 0.5],
            "log_evidence": np.log(0.5),
            "probabilities": [0.5] * 66,
        }
        tests = audit(raw, np.ones(66), np.full(66, 0.9), truth)
        for name, n in (
            ("scenario", 2),
            ("empirical", 66),
            ("conditional", 66),
            ("stopping", 1),
        ):
            self.assertEqual(tests[name]["failed"], n)
