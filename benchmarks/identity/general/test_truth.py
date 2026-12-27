"""Private admission, selected method, corrected evidence and conditional truth."""

import json
import math
import unittest
from copy import deepcopy

import licorne

from .public import SPEC

FIXTURE = json.loads(
    '{"version":"set_trajectory_v1","known_at":30,"domains":[2],"classes":[0,1,0],"states":[{"versions":[{"since":0,"values":[[0]]}]},{"versions":[{"since":0,"values":[[1]]}]},{"versions":[{"since":0,"values":[[0,1]]}]}],"scenarios":[{"weight":1,"prior":[0.4,0.4,0.2],"features":[],"sources":[[{"since":0,"shock":0,"clean":[{"sensitivity":0.92,"specificity":0.94,"omission":0.04,"introduction":0.02,"missing":{"kind":"mcar","rate":0.1}}],"degraded":[{"sensitivity":0.92,"specificity":0.94,"omission":0.04,"introduction":0.02,"missing":{"kind":"mcar","rate":0.1}}]}]]}],"rows":[{"source":0,"valid_at":10,"observed_at":20,"recorded_at":25,"context":false,"reports":[[0]]},{"source":0,"valid_at":11,"observed_at":21,"recorded_at":26,"context":false,"reports":[[1]]}]}'
)


def request():
    return {
        "projection": deepcopy(FIXTURE),
        "selection": SPEC,
        "budget": {
            "chains": 4,
            "burn": 512,
            "draws": 1024,
            "bytes": 536870912,
            "work": 100000000000,
            "seed": 20270111,
        },
        "queries": [[0, 1]],
        "guides": [],
        "anchor": {"row": 1, "field": 0, "earlier": 0},
    }


def run(data):
    return json.loads(licorne.general_truth_v1(json.dumps(data, allow_nan=False)))


class SetTruthTest(unittest.TestCase):
    def test_exact_conditional(self):
        data = request()
        result = run(data)
        self.assertEqual(result["origin"], "set_trajectory_v1")
        self.assertIs(result["publishable"], False)
        self.assertIs(result["abstain"], True)
        self.assertEqual(result["method"], "exact")
        self.assertEqual(result["known_at"], 30)
        self.assertEqual(len(result["worlds"]), 2)
        point = result["anchor"]
        p = list(map(math.exp, point["log_states"]))
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertAlmostEqual(point["multiple"][0], p[2])
        self.assertAlmostEqual(point["disagrees"][0], p[0] + p[2])
        self.assertEqual(point["changed"], [0.0, 1.0])
        self.assertAlmostEqual(point["membership"][1][0], p[1] + p[2])
        data["projection"]["rows"][1]["reports"] = [None]
        self.assertIsNone(run(data)["anchor"]["disagrees"])
        data["projection"]["rows"][1]["reports"] = [[]]
        self.assertEqual(run(data)["anchor"]["disagrees"], [1.0, 0.0])

    def test_refusals(self):
        for delta in (
            {"authority": True},
            {"publishable": True},
            {"anchor": {"row": 1, "earlier": 20, "field": 0}},
            {"anchor": {"row": 2, "earlier": 0, "field": 0}},
            {"anchor": {"row": 1, "earlier": 0, "field": 1}},
            {"anchor": {"row": 1, "earlier": -1, "field": 0}},
            {"method": "partial"},
            {"masses": [0.5, 0.5]},
            {"queries": [[1, 0]]},
        ):
            with self.assertRaises(ValueError):
                run(request() | delta)
        for key, value in (("known_at", 20), ("version", "v1"), ("labels", [0, 0])):
            d = request()
            d["projection"][key] = value
            with self.assertRaises(ValueError):
                run(d)
        d = request()
        d["budget"]["work"] = 5
        with self.assertRaises(ValueError):
            run(d)

    def test_equivalent_histories_preserve_prior_odds(self):
        d = request()
        for row in d["projection"]["rows"]:
            row["reports"] = [None]
        r = run(d)
        self.assertTrue(r["anchor"]["observational_tie"])
        for x, y in zip(r["anchor"]["log_states"], [0.4, 0.4, 0.2], strict=True):
            self.assertAlmostEqual(math.exp(x), y)
        self.assertAlmostEqual(r["probabilities"][0], 1 / 3)
        self.assertIs(r["abstain"], True)

    def test_routing(self):
        d = request()
        d["projection"]["rows"] *= 5
        d["budget"].update(burn=8, draws=16)
        self.assertEqual(run(d)["method"], "partial")
        d["guides"] = [[0, 1]]
        self.assertEqual(run(d)["method"], "guided_split")
        d["guides"] = []
        d["projection"]["classes"] = [0, 0, 0]
        self.assertEqual(run(d)["method"], "collapsed")
