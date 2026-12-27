"""Independent subset recursion, explicit latent sums and reversibility."""

from __future__ import annotations

import json
from functools import cache
from itertools import product
from math import exp, factorial, fsum, log, prod

import numpy as np

from .methods import PRIORS, request, solve


def _prior(prior: dict, n: int) -> tuple[list[float], list[float]]:
    """Closed-form EPPF coefficients V_n(k) and within-block products."""
    family = prior["family"]
    if family in ("ep-v1", "mep-v1"):
        theta = prior.get("theta_ppm", n * prior.get("lambda_ppm", 0)) / 1e6
        discount = prior["discount_ppm"] / 1e6
        return (
            [prod(theta + d * discount for d in range(k)) for k in range(n + 1)],
            [prod(r - discount for r in range(1, s)) for s in range(n + 1)],
        )
    p = prior["success_ppm"] / 1e6
    v = [
        (
            factorial(k)
            if family == "esc-geometric-v1"
            else (n * prior["rate_ppm"] / 1e6) ** k
        )
        for k in range(n + 1)
    ]
    return v, [factorial(s) * p * (1 - p) ** (s - 1) for s in range(n + 1)]


def subset(req: dict) -> tuple[np.ndarray, float]:
    """Carry together and separate numerators for every pair in each cell."""
    n = len(req["scenarios"][0]["log_mass"])
    pairs = req["queries"]
    coeff, cohesion = _prior(req["selection"]["prior"], n)
    full = (1 << n) - 1

    def integrate(component: dict | None) -> np.ndarray:
        @cache
        def block(mask: int) -> float:
            factor = cohesion[mask.bit_count()]
            if component is None:
                return factor
            return factor * fsum(
                p
                * prod(
                    exp(row[h])
                    for i, row in enumerate(component["log_mass"])
                    if (mask >> i) & 1
                )
                for h, p in enumerate(component["prior"])
            )

        @cache
        def recurse(mask: int) -> np.ndarray:
            result = np.zeros((n + 1, 1 + 2 * len(pairs)))
            if mask == 0:
                result[0, 0] = 1.0
                return result
            first = mask & -mask
            b = mask
            while b:
                if b & first:
                    child = recurse(mask ^ b)[:-1] * block(b)
                    for index, (i, j) in enumerate(pairs):
                        endpoint = (1 << i) | (1 << j)
                        if (mask & endpoint) == endpoint and b & endpoint:
                            child[
                                :, 1 + 2 * index + int((b & endpoint) != endpoint)
                            ] += child[:, 0]
                    result[1:] += child
                b = (b - 1) & mask
            return result

        normalized = np.asarray(coeff) @ recurse(full)
        recurse.cache_clear()
        block.cache_clear()
        return normalized

    prior = integrate(None)[0]
    total = sum(
        component["weight"] * integrate(component) for component in req["scenarios"]
    )
    return (total[1:] / total[0]).reshape(-1, 2), log(total[0] / prior)


def explicit(req: dict, worlds: list[list[int]]) -> np.ndarray:
    """Sum each combination of block states under one common scenario."""
    n = len(worlds[0])
    if n > 4:
        raise ValueError("latent sum budget")
    count, size = _prior(req["selection"]["prior"], n)
    values = []
    for world in worlds:
        k = max(world) + 1
        prior = count[k] * prod(size[world.count(b)] for b in range(k))
        values.append(
            prior
            * fsum(
                scenario["weight"]
                * prod(scenario["prior"][h] for h in path)
                * prod(
                    exp(row[path[b]])
                    for b, row in zip(world, scenario["log_mass"], strict=True)
                )
                for scenario in req["scenarios"]
                for path in product(range(len(scenario["prior"])), repeat=k)
            )
        )
    return np.asarray(values) / fsum(values)


def check(max_n: int = 8) -> dict:
    """No fitted thresholds. Report worst discrepancy over the entire grid."""
    error = 0.0
    cases = 0
    if not 2 <= max_n <= 8:
        raise ValueError("oracle roster")
    for n in range(2, max_n + 1):
        for prior in PRIORS:
            req = request(n, prior)
            result = solve(req)
            expected, evidence = subset(req)
            p = np.asarray(result["probabilities"])
            q = np.asarray(result["complements"])
            permuted = solve(
                req
                | {
                    "scenarios": [
                        c | {"log_mass": list(reversed(c["log_mass"]))}
                        for c in req["scenarios"]
                    ]
                }
            )
            permutation = [
                req["queries"].index((n - 1 - j, n - 1 - i)) for i, j in req["queries"]
            ]
            errors = [
                abs(fsum(result["masses"]) - 1.0),
                np.max(np.abs(p + q - 1.0)),
                np.max(np.abs(p - expected[:, 0])),
                np.max(np.abs(q - expected[:, 1])),
                abs(result["log_evidence"] - evidence),
                np.max(np.abs(p - np.asarray(permuted["probabilities"])[permutation])),
            ]
            if n <= 4:
                errors.append(
                    np.max(np.abs(explicit(req, result["worlds"]) - result["masses"]))
                )
            if not all(diff < 1e-10 for diff in errors):
                raise ArithmeticError("oracle mismatch")
            error = max(error, *errors)
            cases += 1
    return {
        "cases": cases,
        "max_error": float(error),
        "max_rows": max_n,
        "publication": False,
    }


if __name__ == "__main__":
    print(json.dumps(check(), allow_nan=False))
