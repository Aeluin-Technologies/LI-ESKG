"""X1 oracle. Direct probability products and independent action-risk sums."""

import json
import math
import sys
import unittest
from collections import Counter
from copy import deepcopy
from itertools import combinations

import licorne
import numpy as np

from .learning_design import ABSENT, BUDGET, WEIGHTS, projection, row
from .methods import PRIORS, solve
from .oracle import _prior
from .posterior import decide
from .subset import LOSSES, reference
from .test_learning import ROWS, direct


def request(n: int, prior: dict = PRIORS[2]) -> dict:
    return {
        "projection": projection(ROWS[:n]),
        "selection": {"profile": "custom_partition_model", "prior": prior},
        "merge_cost": 2.0,
        "split_cost": 1.0,
        "actions": [],
        "work": 10**12,
        "bytes": 536870912,
    }


def distance(x, y) -> float:
    if np.shape(x) != np.shape(y):
        raise ArithmeticError("shape mismatch")
    delta = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
    if not delta < 1e-10:
        raise ArithmeticError("reference mismatch")
    return delta


def risks(labels: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Evaluate every candidate using row memberships and ordered pair errors."""
    n = labels.shape[1]
    result = np.zeros((len(labels), 3))
    for i in range(n):
        matches = labels == labels[:, [i]]
        p = mass @ matches
        fp = matches @ (1 - p)
        fn = (~matches) @ p
        result[:, 0] += (fp + fn) / (n * (n - 1))
        result[:, 1] += (2 * fp + fn) / (n * (n - 1))
        # Conditional entropies for row i, averaged over true worlds.
        unique, inv = np.unique(matches, axis=0, return_inverse=True)
        sizes = np.log(unique.sum(axis=1))
        overlap = unique.astype(float) @ matches.T
        vi = sizes + np.log(matches.sum(axis=1)) @ mass - 2 * (np.log(overlap) @ mass)
        result[:, 2] += vi[inv.ravel()] / (n * math.log(n))
    return result


def compare(n: int, prior: dict) -> float:
    data = request(n, prior)
    pairs = list(combinations(range(n), 2))
    exact = solve(
        {
            "projection": data["projection"],
            "selection": data["selection"],
            "method": "exact",
            "guides": [],
            "queries": pairs,
            "budget": BUDGET,
        }
    )
    worlds, joint = direct(ROWS[:n], [], prior)
    labels = np.asarray(worlds)
    weighted = joint * WEIGHTS
    z = weighted.sum()
    mass = weighted.sum(axis=1) / z
    all_costs = risks(labels, mass)
    slots = np.unique(np.linspace(0, len(worlds) - 1, min(32, len(worlds)), dtype=int))
    ref = reference(data | {"actions": [worlds[i] for i in slots]})
    count = np.bincount(labels.max(axis=1), weights=mass)
    actions = decide(exact, "unqualified", 2, 1)
    old = [next(x["risk"] for x in actions if x["name"] == k) for k in LOSSES]
    error = max(
        distance(ref["log_evidence"], math.log(z)),
        distance(ref["log_evidence"], exact["log_evidence"]),
        distance(ref["counts"], count),
        distance(ref["scenarios"], weighted.sum(axis=0) / z),
        distance(ref["risks"], all_costs[slots]),
        distance(ref["minimum"], old),
        distance([ref["minimum"], ref["runner_up"]], np.sort(all_costs, axis=0)[:2]),
    )
    i, j = np.asarray(pairs).T
    same = labels[:, i] == labels[:, j]
    for key, mask in (("probabilities", same), ("complements", ~same)):
        error = max(
            error, distance(ref[key], exact[key]), distance(ref[key], mass @ mask)
        )
    return error


def profiles(n: int, lower: int = 1):
    if n == 0:
        yield ()
    for size in range(lower, n + 1):
        for rest in profiles(n - size, size):
            yield (size, *rest)


def neutral(prior: dict) -> float:
    """Independent multiplicities of unordered block-size profiles at n=12."""
    n = 12
    data = request(8, prior)
    data["projection"] = projection([row(i % 2, None, None) for i in range(n)])
    ref = reference(data)
    births, joins = _prior(prior, n)
    counts = np.zeros(n)
    pairs = 0.0
    for sizes in profiles(n):
        d = math.prod(
            math.factorial(s) ** m * math.factorial(m)
            for s, m in Counter(sizes).items()
        )
        weight = (
            (math.factorial(n) // d)
            * births[len(sizes)]
            * math.prod(joins[s] for s in sizes)
        )
        counts[len(sizes) - 1] += weight
        pairs += weight * sum(s * (s - 1) for s in sizes) / (n * (n - 1))
    p = pairs / counts.sum()
    return max(
        distance(ref["log_evidence"], n * math.log(math.prod(ABSENT))),
        distance(ref["scenarios"], WEIGHTS),
        distance(ref["counts"], counts / counts.sum()),
        distance(ref["probabilities"], [p] * 66),
        distance(ref["complements"], [1 - p] * 66),
    )


def oracle() -> dict:
    errors = [compare(n, prior) for prior in PRIORS for n in range(2, 9)]
    large = [neutral(prior) for prior in PRIORS]
    return {
        "protocol": "X1",
        "cases": len(errors),
        "profiles": len(large),
        "max_error": max(errors),
        "profile_error": max(large),
        "eligible": False,
        "publication": False,
        "abstain": True,
    }


class Subset(unittest.TestCase):
    def test_explicit_tie_and_cost_direction(self):
        data = request(2, PRIORS[0])
        data["projection"] = projection([row(0, None, None), row(1, None, None)])
        data["actions"] = [[0, 0], [0, 1], [0, 0]]
        ref = reference(data)
        distance(ref["risks"], [[0.5, 1, 0.5], [0.5, 0.5, 0.5], [0.5, 1, 0.5]])
        distance(ref["minimum"], [0.5, 0.5, 0.5])
        distance(ref["runner_up"], [0.5, 1, 0.5])

    def test_permutation_and_common_offsets(self):
        data = request(6)
        ref = reference(data)
        rev = deepcopy(data)
        rev["projection"]["observations"]["rows"].reverse()
        flipped = reference(rev)
        pairs = list(combinations(range(6), 2))
        order = [pairs.index((5 - j, 5 - i)) for i, j in pairs]
        for k in ("probabilities", "complements"):
            distance(np.asarray(ref[k])[order], flipped[k])
        shifted = deepcopy(data)
        shifted["projection"]["observations"]["schema"][0]["mask"]["Mcar"]["absent"] = (
            0.5
        )
        after = reference(shifted)
        for k in (
            "minimum",
            "runner_up",
            "counts",
            "scenarios",
            "probabilities",
            "complements",
        ):
            distance(ref[k], after[k])
        for k in ("minimum", "runner_up", "counts", "scenarios", "log_evidence"):
            distance(ref[k], flipped[k])
        distance(
            after["log_evidence"] - ref["log_evidence"],
            math.fsum(
                math.log(0.5 / (0.05 if r["fields"][0] is None else 0.95))
                for r in data["projection"]["observations"]["rows"]
            ),
        )

    def test_scenario_state_and_class_symmetry(self):
        data = request(7)
        data["actions"] = [[0, 0, 1, 2, 1, 3, 0], list(range(7))]
        ref = reference(data)
        altered = deepcopy(data)
        spec = altered["projection"]
        index = [2, 0, 3, 1]
        spec["states"] = [spec["states"][i] for i in index]
        spec["classes"] = [1 - spec["classes"][i] for i in index]
        for s in spec["scenarios"]:
            s["prior"] = [s["prior"][i] for i in index]
        spec["scenarios"].reverse()
        flipped = reference(altered)
        distance(ref["scenarios"], flipped["scenarios"][::-1])
        for k in (
            "minimum",
            "runner_up",
            "counts",
            "risks",
            "probabilities",
            "complements",
            "log_evidence",
        ):
            distance(ref[k], flipped[k])

    def test_reject_inconsistent_typed_inputs(self):
        for fault in (
            {"source": 2},
            {"document": 1},
            {"fields": [None]},
            {"fields": [None, {"Category": 2}]},
            {"time": -1},
        ):
            data = deepcopy(request(5))
            data["projection"]["observations"]["rows"][2].update(fault)
            with self.assertRaises(ValueError):
                reference(data)

    def test_refusals(self):
        data = request(4)
        ref = reference(data)
        limited = data | {k: ref[k] for k in ("work", "bytes")}
        self.assertEqual(reference(limited), ref)
        for patch in (
            {"work": ref["work"] - 1},
            {"bytes": ref["bytes"] - 1},
            {"work": 10**12 + 1},
            {"bytes": 536870913},
            {"actions": [[0, 2, 1, 1]]},
            {"actions": [[0, 1]]},
            {"actions": [[0, 0, 0, 0]] * 513},
            {"actions": [[1, 2, 3, 4]]},
            {"guides": []},
            {"labels": []},
            {"merge_cost": 0.0},
            {"split_cost": 1001.0},
            {
                "selection": {
                    "profile": "custom_partition_model",
                    "prior": {"family": "ordered-v1"},
                }
            },
            {"projection": projection(ROWS * 2)},
            {"projection": projection(ROWS[:1])},
        ):
            with self.assertRaises(ValueError):
                reference(data | patch)
        with self.assertRaises(ValueError):
            licorne.general_subset_v1('{"bytes":1,' + json.dumps(data)[1:])
        self.assertEqual(
            len(reference(data | {"actions": [[0] * 4] * 512})["risks"]), 512
        )

    def test_rare_mass_is_preserved_or_refused(self):
        data = request(4)
        alternatives = data["projection"]["scenarios"]
        alternatives[0]["weight"] = 1e-60
        alternatives[1]["weight"] += WEIGHTS[0]
        self.assertGreater(reference(data)["scenarios"][0], 0)
        alternatives[0]["weight"] = 1e-180
        with self.assertRaises(ValueError):
            reference(data)


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private X1 oracle failed", file=sys.stderr)
    print(json.dumps(oracle(), allow_nan=False))
