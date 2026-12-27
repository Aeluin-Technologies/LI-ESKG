"""G1 private schedules. Neither schedule is a new observation law."""

import json
import unittest

import licorne
import numpy as np

from .methods import PRIORS
from .test_literal import ROWS, case, solve


class Groups(unittest.TestCase):
    def test_withhold_infinite_contrasts(self):
        from .group import contrast

        a = np.array([1.0, np.inf, np.inf, 2.0])
        b = np.array([0.5, 1.0, np.inf, np.inf])
        with np.errstate(invalid="raise"):
            np.testing.assert_equal(contrast(a, b), [0.5, np.nan, np.nan, np.nan])

    def test_matched_schedules(self):
        rows = [["A", ""], ["A", "X"], ["Ab", "X"], [None, "X"], ["A", None]]
        data = case(rows)
        exact = solve(data)
        data["method"] = "collapsed"
        ordinary = solve(data)
        self.assertNotIn("comparison", ordinary)
        for arm in ("GG", "FG"):
            request = data | {"schedule": arm}
            plain = solve(request)
            seen = list(range(len(data["queries"])))
            replay = solve(request | {"monitor": seen})
            info = replay["comparison"]
            self.assertEqual(info["schedule"], arm)
            self.assertFalse(replay["publishable"])
            self.assertEqual(replay["origin"], "private_study_v1")
            self.assertEqual(sum(info["updates"]) > 0, arm == "FG")
            self.assertEqual(sum(info["changes"]) > 0, arm == "FG")
            self.assertEqual(len(replay["worlds"]), 4096)
            self.assertEqual(len(replay["log_weights"]), 4096)
            self.assertGreater(replay["work"], ordinary["work"])
            self.assertGreater(replay["bytes"], ordinary["bytes"])
            for key, value in plain.items():
                if key not in ("conditional", "work", "bytes"):
                    self.assertEqual(value, replay[key])
            traces = np.array(replay["conditional"]).reshape(4, 1024, -1, 2)
            spread = np.ptp(traces[:, :, :, 0].mean(axis=1), axis=0)
            self.assertAlmostEqual(max(spread), replay["max_gap"], places=12)
            self.assertEqual((spread > 0.1).sum(), info["gaps"])
            for j, key in enumerate(("probabilities", "complements")):
                np.testing.assert_allclose(
                    traces[:, :, :, j].mean(axis=(0, 1)),
                    replay[key],
                    atol=1e-10,
                    rtol=0,
                )
                np.testing.assert_allclose(replay[key], exact[key], atol=0.05, rtol=0)
            for resource in ("work", "bytes"):
                with self.assertRaises(ValueError):
                    solve(
                        request
                        | {"budget": data["budget"] | {resource: plain[resource] - 1}}
                    )
            with self.assertRaises(ValueError):
                licorne.general_infer(json.dumps(request))

    def test_reject_other_targets(self):
        data = case(ROWS) | {"method": "collapsed", "schedule": "FG"}
        for override in (
            {"method": "exact"},
            {"law": case(ROWS, "LiteralRedrawV1")["law"]},
            {"selection": data["selection"] | {"prior": PRIORS[0]}},
            *(
                {"schedule": name}
                for name in (None, "", "ordinary", "gg", "Single", 1, {})
            ),
        ):
            with self.assertRaises(ValueError):
                solve(data | override)
