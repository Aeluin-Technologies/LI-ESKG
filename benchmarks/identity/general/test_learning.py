"""Independent direct sums for uncertain membership and a held-out experiment."""

import json
import math
import sys
import unittest
from copy import deepcopy
from functools import cache
from itertools import combinations

import licorne
import numpy as np

from .learning_design import (
    ABSENT,
    ERROR,
    GRID,
    PRIORS,
    STATES,
    WEIGHTS,
    predict,
    request,
    review,
    row,
)
from .oracle import _prior
from .test_literal import partitions

ROWS = [
    row(i % 2, x, y)
    for i, (x, y) in enumerate(
        ((0, 0), (0, 1), (None, 0), (1, 1), (1, 1), (None, None), (1, 0), (1, None))
    )
]


def case(n: int = 4, prior: dict = PRIORS[2]) -> dict:
    reviews = [review(0, 1, True, weak=True)]
    if n >= 3:
        reviews.extend([review(0, 2, False, weak=True), review(1, 2, True)])
    return request(
        ROWS[:n] + ROWS[:2],
        [{"size": n, "reviews": reviews}, {"size": 2, "reviews": []}],
        ROWS[:n][::-1],
        prior,
    )


def emission(record, h: int, b: float) -> float:
    """Sum good and bad quality events on the probability scale."""

    def field(k, error):
        value = record["fields"][k]
        if value is None:
            return ABSENT[k]
        correct = value["Category"] == STATES[h][k]
        return (1 - ABSENT[k]) * (1 - error / 2 if correct else error / 2)

    return math.fsum(
        p
        * math.prod(
            field(k, (1 + g) / 2 if bad else g)
            for k, g in enumerate(ERROR[record["source"]])
        )
        for bad, p in enumerate((1 - b, b))
    )


def direct(rows, reviews, prior):
    """Prior normalization includes even worlds ruled out by a review."""
    n = len(rows)
    counts, sizes = _prior(prior, n)
    likelihood = [
        [[emission(r, h, b) for h in range(4)] for r in rows] for _, b in GRID
    ]

    @cache
    def block(members):
        return np.array(
            [
                math.fsum(
                    (q if x == y else 1 - q)
                    / 2
                    * math.prod(likelihood[t][i][h] for i in members)
                    for h, (x, y) in enumerate(STATES)
                )
                for t, (q, _) in enumerate(GRID)
            ]
        )

    values = []
    base = []
    worlds = []
    for z in partitions(n):
        k = 1 + max(z)
        base.append(counts[k] * math.prod(sizes[z.count(l)] for l in range(k)))
        weight = base[-1]
        for r in reviews:
            prob = (
                r[
                    "sensitivity_ppm"
                    if z[r["left"]] == z[r["right"]]
                    else "false_positive_ppm"
                ]
                / 1e6
            )
            weight *= prob if r["positive"] else 1 - prob
        contribution = np.full(4, weight, dtype=float)
        for label in range(k):
            contribution *= block(tuple(i for i, v in enumerate(z) if v == label))
        values.append(contribution)
        worlds.append(z)
    block.cache_clear()
    return worlds, np.asarray(values) / math.fsum(base)


def oracle():
    maximum = 0.0
    cases = 0
    for prior in PRIORS:
        for n in range(2, 9):
            data = case(n, prior)
            result = predict(data)
            training = np.ones(4)
            rows = data["projection"]["observations"]["rows"]
            for panel in data["panels"]:
                k = panel["size"]
                _, m = direct(rows[:k], panel["reviews"], prior)
                training *= m.sum(axis=0)
                rows = rows[k:]
            w = training * WEIGHTS
            mass = w.sum()
            w /= mass
            worlds, likelihood = direct(data["forecast"], [], prior)
            p = likelihood @ w
            evidence = p.sum()
            p /= evidence
            expected = {
                "log_evidence": np.log(training),
                "weights": w,
                "training_log_mass": math.log(mass),
                "prediction_log_mass": math.log(evidence),
                "masses": p,
            }
            for same, key in enumerate(("complements", "probabilities")):
                expected[key] = [
                    math.fsum(
                        v
                        for z, v in zip(worlds, p, strict=True)
                        if (z[i] == z[j]) == same
                    )
                    for i, j in data["queries"]
                ]
            if result["worlds"] != list(map(list, worlds)):
                raise ArithmeticError("worlds")
            for key, ref in expected.items():
                actual = np.asarray(result[key])
                if actual.shape != np.shape(ref):
                    raise ArithmeticError("shape")
                error = float(np.max(abs(actual - ref)))
                if not error < 1e-10:
                    raise ArithmeticError("oracle mismatch")
                maximum = max(maximum, error)
            cases += 1
    return {
        "protocol": "U1",
        "cases": cases,
        "max_error": maximum,
        "eligible": False,
        "abstain": True,
        "publication": False,
    }


class Learning(unittest.TestCase):
    def close(self, x, y):
        self.assertLess(float(np.max(abs(np.asarray(x) - np.asarray(y)))), 1e-10)

    def test_complete_and_inconsistent_reviews(self):
        data = case()
        groups = [0, 0, 1, 2, 3, 3]
        data["panels"] = [
            {
                "size": 6,
                "reviews": [
                    review(i, j, groups[i] == groups[j])
                    for i, j in combinations(range(6), 2)
                ],
            }
        ]
        result = predict(data)
        trusted = json.loads(
            licorne.general_fit(
                json.dumps(
                    {
                        "projection": data["projection"],
                        "groups": groups,
                        "features": [],
                        "betas": [[] for _ in GRID],
                        "penalty": 0,
                    }
                )
            )
        )
        self.close(trusted["weights"], result["weights"])
        self.close(
            np.array(result["log_evidence"]) - trusted["log_evidence"],
            math.log(6**4 / math.prod(range(6, 12))),
        )
        data["panels"][0]["reviews"] = [
            review(0, 1, True),
            review(0, 2, False),
            review(1, 2, True),
        ]
        with self.assertRaises(ValueError):
            predict(data)

    def test_forecast_does_not_train_and_is_mixed_before_normalization(self):
        data = case(6)
        first = predict(data)
        data["forecast"] = [row(0, 0, 1)] * 6
        second = predict(data)
        for key in ("weights", "log_evidence", "training_log_mass"):
            self.assertEqual(first[key], second[key])
        self.assertNotEqual(first["masses"], second["masses"])
        wrong = np.zeros(len(first["masses"]))
        for t, weight in enumerate(first["weights"]):
            control = deepcopy(data)
            scenarios = control["projection"]["scenarios"]
            control["projection"]["scenarios"] = [scenarios[t] | {"weight": 1.0}]
            wrong += weight * np.asarray(predict(control)["masses"])
        self.assertGreater(float(np.max(abs(wrong - second["masses"]))), 1e-4)

    def test_aliases_and_offsets(self):
        data = case()
        projection = data["projection"]
        s = projection["scenarios"][0]
        projection["scenarios"] = [s | {"weight": w} for w in WEIGHTS]
        self.close(predict(data)["weights"], WEIGHTS)
        data = case()
        before = predict(data)
        for r in data["projection"]["observations"]["rows"]:
            r["fields"] = [None, None]
        for field in data["projection"]["observations"]["schema"]:
            field["mask"]["Mcar"]["absent"] = 1e-12
        result = predict(data)
        self.close(result["weights"], WEIGHTS)
        self.assertLess(result["training_log_mass"], -300)
        self.assertNotEqual(before["weights"], result["weights"])

    def test_reverse_rows_with_reviews_and_restore_both_tails(self):
        data = case(6)
        first = predict(data)
        rows = data["projection"]["observations"]["rows"]
        data["projection"]["observations"]["rows"] = rows[:6][::-1] + rows[6:][::-1]
        data["forecast"].reverse()
        panel = data["panels"][0]
        panel["reviews"] = sorted(
            [
                r | {"left": 5 - r["right"], "right": 5 - r["left"]}
                for r in panel["reviews"]
            ],
            key=lambda r: (r["left"], r["right"]),
        )
        other = predict(data)
        permutation = [
            data["queries"].index((5 - j, 5 - i)) for i, j in data["queries"]
        ]
        for k in ("probabilities", "complements"):
            self.close(first[k], np.asarray(other[k])[permutation])
        for k in (
            "log_evidence",
            "weights",
            "training_log_mass",
            "prediction_log_mass",
        ):
            self.close(first[k], other[k])

    def test_numerical_refusal_and_maximum_frame(self):
        data = case(8)
        bad = deepcopy(data)
        bad["projection"]["scenarios"][0]["prior"] = [1e-310, 0.3, 0.3, 0.4]
        with self.assertRaises(ValueError):
            predict(bad)
        data["panels"] = [{"size": 8, "reviews": []}] * 64
        data["projection"]["observations"]["rows"] = ROWS * 64
        output = predict(data)
        self.assertEqual(len(output["masses"]), 4140)
        self.assertGreater(output["work"], 1000000)
        self.assertGreater(output["bytes"], 100000)
        for key in ("work", "bytes"):
            with self.assertRaises(ValueError):
                predict(data | {"budget": data["budget"] | {key: output[key] - 1}})

    def test_admission(self):
        def refused(update):
            with self.assertRaises(ValueError):
                predict(case() | update)

        for size in (0, 1, 5, 9):
            refused({"panels": [{"size": size, "reviews": []}]})
        refused({"panels": []})
        refused({"panels": [{"size": 2, "reviews": []}] * 65})
        refused({"forecast": ROWS + [ROWS[0]]})
        refused({"forecast_reviews": []})
        refused({"queries": [(1, 1)]})
        refused({"queries": [(0, 1), (0, 1)]})
        for item in ({"work": 1}, {"bytes": 1}):
            refused({"budget": case()["budget"] | item})
        for bad in (
            [review(1, 0, True)],
            [review(0, 6, True)],
            [review(0, 1, True)] * 2,
            [review(0, 1, True) | {"sensitivity_ppm": 1000001}],
            [review(0, 1, True) | {"false_positive_ppm": 1000000}],
            [review(0, 1, True) | {"positive": 1}],
            [review(0, 1, True) | {"score": 0.95}],
        ):
            refused({"panels": [{"size": 6, "reviews": bad}]})
        changed = case()["projection"]
        changed["scenarios"][0]["channel_scenario"]["documents"] = [0.2]
        refused({"projection": changed})
        for wire in (
            '{"panels":[],"panels":[]}',
            '{"private":"sensitive"}',
            '{"value":1e-512}',
        ):
            with self.assertRaises(ValueError) as caught:
                licorne.general_learn_v1(wire)
            self.assertNotIn("sensitive", str(caught.exception))


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("U1 oracle failed", file=sys.stderr)
    print(json.dumps(oracle(), allow_nan=False))
