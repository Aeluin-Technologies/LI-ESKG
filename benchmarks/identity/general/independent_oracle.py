"""I1 exact checks independent of accepted empirical frequencies."""

import json
import math
import sys
from itertools import product

import numpy as np
from scipy.special import gammaln, logsumexp, poch

from .independent import (
    ABSENT,
    ARMS,
    BAD,
    ERROR,
    PI,
    PRIVATE,
    SEED,
    STATES,
    WEIGHTS,
    oracle,
    panel,
    simulate,
)
from .methods import solve
from .test_learning import ROWS
from .test_subset import distance


def emissions(rows: list[dict], bad: float) -> np.ndarray:
    """Direct probability-scale sum over quality and corruption."""

    def value(r: dict, state: tuple, poor: bool) -> float:
        p = 1.0
        for j, observed in enumerate(r["fields"]):
            if observed is None:
                p *= ABSENT[j]
                continue
            e = ERROR[r["source"]][j]
            e = (1 + e) / 2 if poor else e
            p *= (1 - ABSENT[j]) * (
                e / 2 + (1 - e) * (observed["Category"] == state[j])
            )
        return p

    return np.array(
        [
            [
                (1 - bad) * value(r, state, False) + bad * value(r, state, True)
                for state in STATES
            ]
            for r in rows
        ]
    )


def tangent(
    likelihood: np.ndarray, alpha: np.ndarray, weight: float, theta: int
) -> tuple[float, float]:
    """Recover the absolute bound from uncentered probabilities and check its density ratio."""
    n = len(likelihood)
    x = alpha * (1 + n / theta)
    for _ in range(64):
        v = x * likelihood
        x = alpha + (v / v.sum(axis=1, keepdims=True)).sum(axis=0)
    z = likelihood @ x
    z *= max(1.0, np.max(likelihood.T @ (1 / z)) / 0.999999)
    a = likelihood / z[:, None]
    rate = 1 - a.sum(axis=0) - 1e-12
    slack = 1 - rate - a.sum(axis=0)
    if np.min(rate) <= 0 or np.min(slack) <= 0:
        raise ArithmeticError("invalid tangent")
    common = math.log(weight / poch(theta, n))
    bound = common + np.log(z).sum() - n - alpha @ np.log(rate)
    worst = 0.0
    for y in (x, x[::-1], alpha, alpha * 0.01, alpha * 10):
        target = (
            common
            + ((alpha - 1) * np.log(y) - y - gammaln(alpha)).sum()
            + np.log(likelihood @ y).sum()
        )
        proposal = (
            bound
            + (
                (alpha - 1) * np.log(y)
                - rate * y
                - gammaln(alpha)
                + alpha * np.log(rate)
            ).sum()
        )
        r = a @ y
        ratio = (np.log(r) + 1 - r).sum() - slack @ y
        if ratio > 0 or target > proposal + 1e-12:
            raise ArithmeticError("failed domination")
        worst = max(worst, distance(ratio, target - proposal))
    return float(bound), worst


def compare(arm: str, n: int) -> dict:
    rows = ROWS[:n]
    data = panel(arm, rows, SEED)
    theta = 2 if arm == "dp" else n
    truth = oracle(data)
    exhaustive = solve(data | {"method": "exact"})
    run, _ = simulate(data, 64)
    scores = {
        tuple(w): v
        for w, v in zip(exhaustive["worlds"], exhaustive["log_weights"], strict=True)
    }
    errors = {
        "scores": distance(
            [scores[tuple(w)] for w in run["worlds"]], run["log_weights"]
        ),
        "tangent": 0.0,
    }
    allocation = np.array(list(product(range(4), repeat=n)))
    counts = np.stack([(allocation == h).sum(axis=1) for h in range(4)], axis=1)
    joint = []
    bounds = []
    tails = np.zeros((len(data["queries"]), 2))
    for w, pi, b in zip(WEIGHTS, PI, BAD, strict=True):
        alpha = theta * np.asarray(pi)
        likelihood = emissions(rows, b)
        envelope, delta = tangent(likelihood, alpha, w, theta)
        bounds.append(envelope)
        errors["tangent"] = max(errors["tangent"], delta)
        prior = poch(alpha, counts).prod(axis=1) / poch(theta, n)
        errors["normalization"] = max(
            errors.get("normalization", 0.0), distance(prior.sum(), 1.0)
        )
        mass = w * prior * likelihood[np.arange(n), allocation].prod(axis=1)
        joint.append(mass.sum())
        for k, (i, j) in enumerate(data["queries"]):
            same = allocation[:, i] == allocation[:, j]
            a = alpha[allocation[:, i]]
            tails[k, 0] += np.sum(mass * same / (1 + a))
            tails[k, 1] += np.sum(mass * np.where(same, a / (1 + a), 1.0))
    z = math.fsum(joint)
    tails /= z
    errors["mixture"] = distance(np.asarray(joint) / z, truth["scenarios"])
    errors["bound"] = distance(logsumexp(bounds), run["log_bound"])
    if run["log_bound"] < math.log(z):
        raise ArithmeticError("impossible acceptance")
    for record in (truth, exhaustive):
        for name, value in (
            ("probabilities", tails[:, 0]),
            ("complements", tails[:, 1]),
            ("log_evidence", math.log(z)),
        ):
            errors[name] = max(errors.get(name, 0.0), distance(value, record[name]))
    return {
        "arm": arm,
        "n": n,
        "allocations": 2 * len(allocation),
        "partitions": len(scores),
        "errors": errors,
        "acceptance": math.exp(math.log(z) - run["log_bound"]),
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private I1 oracle failed", file=sys.stderr)
    cases = [compare(arm, n) for arm in ARMS for n in range(2, 9)]
    print(
        json.dumps(
            {
                "protocol": "I1",
                "cases": cases,
                "maximum": max(max(v["errors"].values()) for v in cases),
                **PRIVATE,
            },
            allow_nan=False,
        )
    )
