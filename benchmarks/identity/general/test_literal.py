"""L1 independent direct Dirichlet moments and private wire checks."""

import json
import math
import unittest
from collections import Counter
from itertools import combinations

import licorne
import numpy as np

from .methods import request

TRAIN = [["Ab", "X"], ["Abc", None], ["A", ""], ["😀", "1"]]
ROWS = [
    ["A", ""],
    ["λ", None],
    ["A", None],
    [None, "X"],
    ["λ", "X"],
    ["", "1"],
    ["Abc", "😀"],
    ["A", "1"],
]


def case(rows, name="LiteralUrnV1"):
    data = request(len(rows))
    return {
        "law": {name: {"training": TRAIN, "rows": rows}},
        "selection": data["selection"],
        "budget": data["budget"],
        "method": "exact",
        "queries": data["queries"],
        "monitor": [],
    }


def solve(data):
    return json.loads(licorne.general_study_v1(json.dumps(data, allow_nan=False)))


def base(field, text):
    total = 1.0
    for j in range(min(3, len(text) + 1)):
        emitted = [
            r[field][j : j + 1]
            for r in TRAIN
            if r[field] is not None and len(r[field]) >= j
        ]
        total *= (emitted.count(text[j : j + 1]) * 1112065 + 1) / (
            (1 + len(emitted)) * 1112065
        )
    return total


def partitions(size):
    if size == 1:
        yield (0,)
        return
    for prefix in partitions(size - 1):
        for label in range(max(prefix) + 2):
            yield (*prefix, label)


def direct(rows, shared):
    n = len(rows)
    joint = {}
    for z in partitions(n):
        k = 1 + max(z)
        prior = (
            n**k
            * math.prod(math.factorial(m - 1) for m in Counter(z).values())
            / math.prod(range(n, 2 * n))
        )
        value = 1.0
        for b in range(k):
            for field in range(2):
                counts = Counter(
                    row[field]
                    for i, row in enumerate(rows)
                    if z[i] == b and row[field] is not None
                )
                for x, c in counts.items():
                    value *= math.prod(
                        base(field, x) + int(shared) * j for j in range(c)
                    )
                if shared:
                    value /= math.factorial(counts.total())
        joint[z] = prior * value
    evidence = math.fsum(joint.values())
    return {z: v / evidence for z, v in joint.items()}, math.log(evidence)


class Literal(unittest.TestCase):
    def test_exact(self):
        for rows in (
            ROWS,
            ROWS[::-1],
            [[None, None]] * 4,
            [["", ""], [None, None]],
            [["😀", "X"], ["😀", "X"]],
        ):
            for shared in (True, False):
                result = solve(
                    case(rows, "LiteralUrnV1" if shared else "LiteralRedrawV1")
                )
                self.assertFalse(result["publishable"])
                self.assertEqual(result["conditional"], [])
                expected, evidence = direct(rows, shared)
                self.assertEqual([tuple(w) for w in result["worlds"]], list(expected))
                self.assertLess(abs(result["log_evidence"] - evidence), 1e-10)
                self.assertLess(abs(sum(result["masses"]) - 1), 1e-10)
                np.testing.assert_allclose(
                    result["masses"], list(expected.values()), rtol=0, atol=1e-10
                )
                for agree, name in ((True, "probabilities"), (False, "complements")):
                    target = [
                        math.fsum(
                            p for z, p in expected.items() if (z[i] == z[j]) == agree
                        )
                        for i, j in combinations(range(len(rows)), 2)
                    ]
                    np.testing.assert_allclose(result[name], target, rtol=0, atol=1e-10)
                if not shared:
                    np.testing.assert_allclose(
                        result["probabilities"], 1 / (len(rows) + 1), rtol=0, atol=1e-10
                    )

    def test_conditional(self):
        for rows in (ROWS[:2], ROWS):
            data = case(rows)
            exact = solve(data)
            data["method"] = "collapsed"
            replay = solve(data)
            monitored = list(range(len(data["queries"])))
            result = solve(data | {"monitor": monitored})
            for k in (
                "worlds",
                "log_weights",
                "scenarios",
                "probabilities",
                "complements",
            ):
                self.assertEqual(result[k], replay[k])
            traces = np.asarray(result["conditional"])
            self.assertEqual(traces.shape, (4096 * len(monitored), 2))
            self.assertTrue((traces > 0).all())
            np.testing.assert_allclose(traces.sum(axis=1), 1, rtol=0, atol=1e-12)
            means = traces.reshape(4096, -1, 2).mean(axis=0)
            for k, name in enumerate(("probabilities", "complements")):
                np.testing.assert_allclose(
                    means[:, k], result[name], rtol=0, atol=1e-10
                )
                np.testing.assert_allclose(
                    means[:, k],
                    exact[name],
                    rtol=0,
                    atol=1e-10 if len(rows) == 2 else 0.05,
                )

    def test_monitor_budget_and_veto(self):
        from .literal import STUDY, precision

        data = case(ROWS)
        data["method"] = "collapsed"
        data["budget"] = STUDY
        full = solve(data | {"monitor": [2, 17]})
        self.assertEqual(precision(full, [2, 17])["checked"], 4)
        with self.assertRaises(ValueError):
            precision(full, [17, 2])
        with self.assertRaises(ValueError):
            solve(
                data
                | {"monitor": [2, 17], "budget": STUDY | {"bytes": full["bytes"] - 1}}
            )
        full["conditional"][0][0] = 0
        with self.assertRaises(ValueError):
            precision(full, [2, 17])
        two = solve(
            case(ROWS[:2]) | {"method": "collapsed", "budget": STUDY, "monitor": [0]}
        )
        self.assertEqual(precision(two, [0])["passed"], 0)

    def test_limits(self):
        data = case(ROWS)
        budget = data["budget"] | {"burn": 1, "draws": 2, "chains": 2}
        data.update(
            method="collapsed",
            budget=budget,
            monitor=list(range(32)),
            queries=list(combinations(range(9), 2)),
        )

        def roster(n):
            return {
                "LiteralUrnV1": {"training": TRAIN * 1024, "rows": [["𐀀🙂a", None]] * n}
            }

        result = solve(data | {"law": roster(864)})
        self.assertEqual(len(result["conditional"]), 128)
        for override in (
            {"law": roster(865)},
            {"monitor": list(range(33))},
            {"method": "exact", "monitor": []},
        ):
            with self.assertRaises(ValueError):
                solve(data | {"law": roster(9)} | override)

    def test_refusals(self):
        data = case(ROWS)
        for override in (
            {
                "law": {
                    "LiteralUrnV1": {"training": TRAIN, "rows": [["abcd", None]] * 8}
                }
            },
            {"law": {"LiteralUrnV1": {"training": [], "rows": ROWS}}},
            {"law": {"LiteralUrnV1": {"training": TRAIN * 1025, "rows": ROWS}}},
            {"law": {"LiteralUrnV1": {"training": TRAIN, "rows": [[""]] * 8}}},
            {
                "law": data["law"]
                | {"LiteralRedrawV1": {"training": TRAIN, "rows": ROWS}}
            },
            {"law": {"other": {}}},
            {"method": "partial"},
            {"classes": [0]},
            {"monitor": [0]},
            {"budget": data["budget"] | {"bytes": 1}},
            {"budget": data["budget"] | {"work": 1}},
            *(
                {"method": "collapsed", "monitor": m}
                for m in ([1, 1], [1, 0], [28], list(range(33)))
            ),
        ):
            with self.assertRaises(ValueError):
                solve(data | override)
        with self.assertRaises(ValueError):
            licorne.general_infer(json.dumps(data))
