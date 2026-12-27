"""X3 verification by full-world grouping and direct placement products."""

import json
import math
from copy import deepcopy
from functools import cache
from itertools import combinations

import numpy as np

from .learning_design import GRID, STATES, WEIGHTS, projection, row
from .methods import PRIORS
from .oracle import _prior
from .pair_condition import integrate
from .test_learning import ROWS, direct, emission
from .test_subset import distance, request


def canonical(values) -> tuple:
    ids = {}
    return tuple(ids.setdefault(x, len(ids)) for x in values)


def grouped(n: int, prior: dict) -> tuple:
    worlds, joint = direct(ROWS[:n], [], prior)
    mass = joint @ WEIGHTS
    mass /= mass.sum()
    pairs = list(combinations(range(n), 2))
    series = integrate(request(n, prior), worlds, pairs)
    labels = np.asarray(worlds)
    error = groups = 0
    for q, (i, j) in enumerate(pairs):
        keys = {}
        codes = []
        for z in worlds:
            key = canonical(value for r, value in enumerate(z) if r not in (i, j))
            codes.append(keys.setdefault(key, len(keys)))
        groups += len(keys)
        link = labels[:, i] == labels[:, j]
        totals = np.stack(
            [np.bincount(codes, weights=mass * b) for b in (link, ~link)], axis=1
        )
        expected = totals / totals.sum(axis=1, keepdims=True)
        measured = series[:, q]
        _, first = np.unique(codes, return_index=True)
        if not np.array_equal(measured, measured[first][codes]):
            raise ArithmeticError("dependence on erased assignments")
        target = totals.sum(axis=0)
        squared = (measured[:, 0] - target[0]) ** 2
        error = max(
            error,
            distance(measured, expected[codes]),
            distance(mass @ measured, target),
            distance(mass @ (squared + measured.prod(axis=1)), target.prod()),
        )
    return error, groups, len(worlds) * len(pairs)


def insertions(rows: list, prior: dict, z: tuple, pair: tuple) -> tuple:
    """Enumerate both assignments in sequence without using the recurrence."""
    n = len(z)
    v, s = _prior(prior, n)
    i, j = pair
    reduced = canonical(x for r, x in enumerate(z) if r not in pair)
    k = len(set(reduced))

    @cache
    def block(indices):
        return [
            s[len(indices)]
            * math.fsum(
                (q if x == y else 1 - q)
                / 2
                * math.prod(emission(rows[r], h, b) for r in indices)
                for h, (x, y) in enumerate(STATES)
            )
            for q, b in GRID
        ]

    tails = [[], []]
    for a in range(k + 1):
        for b in range(k + 1 + int(a == k)):
            full = list(reduced)
            full.insert(i, a)
            full.insert(j, b)
            blocks = [
                block(tuple(r for r, x in enumerate(full) if x == group))
                for group in range(1 + max(full))
            ]
            mass = v[len(blocks)] * math.fsum(
                w * math.prod(f[t] for f in blocks) for t, w in enumerate(WEIGHTS)
            )
            tails[int(a != b)].append(mass)
    block.cache_clear()
    counts = list(map(len, tails))
    if counts != [k + 1, k * k + k + 1]:
        raise ArithmeticError("placement coverage")
    values = np.asarray([math.fsum(side) for side in tails])
    return values / values.sum(), sum(counts)


def boundary(n: int, prior: dict, neutral: bool) -> tuple:
    rows = [row(i % 2, None, None) for i in range(n)] if neutral else (ROWS * 2)[:n]
    pairs = [(0, 1), (0, n - 1), (2, 5)]
    draws = [
        (0,) * n,
        tuple(range(n)),
        tuple(i // 3 for i in range(n)),
        (0, 1, 1) + (0,) * (n - 3),
    ]
    data = request(2, prior) | {"projection": projection(rows)}
    actual = integrate(data, draws, pairs)
    count = 0
    error = 0
    for z, trace in zip(draws, actual, strict=True):
        for query, pair in enumerate(pairs):
            expected, size = insertions(rows, prior, z, pair)
            count += size
            error = max(error, distance(trace[query], expected))
    reverse = [canonical(reversed(z)) for z in draws]
    flipped = [(n - 1 - j, n - 1 - i) for i, j in pairs]
    other = integrate(
        data | {"projection": projection(rows[::-1])}, reverse, sorted(flipped)
    )
    error = max(
        error, distance(actual, other[:, [sorted(flipped).index(p) for p in flipped]])
    )
    # MCAR probabilities are common across states, sources and scenarios.
    changed = deepcopy(data)
    for field in changed["projection"]["observations"]["schema"]:
        field["mask"]["Mcar"]["absent"] = 0.7
    return max(error, distance(actual, integrate(changed, draws, pairs))), count


def rare(n: int, fields: int) -> float:
    """Independent binary states with two contradictory repeated reports."""
    d = request(2, PRIORS[0])
    noise = 1e-12
    schema = {
        "kind": {"Category": {"mass": [noise, noise, 1 - 2 * noise]}},
        "mask": {"Mcar": {"absent": 0.1}},
    }
    reports = [{"Category": i} for i in range(2)]
    rows = [
        {
            "source": 0,
            "document": 0,
            "time": 0,
            "fields": [reports[i] if i < 2 else None] * fields,
        }
        for i in range(n)
    ]
    states = [{"versions": [{"since": 0, "fields": [v] * fields}]} for v in reports]
    params = {
        "bad": 0.0,
        "stale": 0.0,
        "error": [noise] * fields,
        "absence": [0.1] * fields,
    }
    d["projection"] = {
        "classes": [0, 1],
        "states": states,
        "observations": {"schema": [schema] * fields, "rows": rows},
        "scenarios": [
            {
                "prior": [0.5, 0.5],
                "weight": 1.0,
                "channel_scenario": {"documents": [0.0], "sources": [params]},
            }
        ],
    }
    try:
        pair = integrate(d, [list(range(n))], [(0, 1)])[0, 0]
    except ValueError:
        if fields == 16:
            return 0.0
        raise
    if fields == 16:
        raise ArithmeticError("lost tail accepted")
    # Remaining singleton blocks carry uninformative reports. Under DP(1),
    # same and different placement weights are 2k+1 and k²+k+1.
    k = n - 2
    hit = (1 - noise + noise**2) ** fields
    miss = (noise**2) ** fields
    a = (2 * k + 1) * hit * miss
    b = (k * k + k + 1) * ((hit + miss) / 2) ** 2
    return distance(pair / np.asarray([a / (a + b), b / (a + b)]), [1.0, 1.0])


def oracle() -> dict:
    cases = [grouped(n, p) for n in range(2, 9) for p in PRIORS]
    controls = [
        boundary(n, p, neutral)
        for n in (12, 13)
        for p in PRIORS
        for neutral in (False, True)
    ]
    rel = max(rare(2, 2), rare(13, 8), rare(13, 16))
    return {
        "protocol": "X3",
        "eligible": False,
        "abstain": True,
        "publication": False,
        "cases": len(cases),
        "groups": sum(x[1] for x in cases),
        "world_queries": sum(x[2] for x in cases),
        "controls": len(controls),
        "placements": sum(x[1] for x in controls),
        "max_error": max(x[0] for x in cases + controls),
        "rare_relative": rel,
        "lost_tail_refused": True,
    }


if __name__ == "__main__":
    print(json.dumps(oracle(), sort_keys=True, allow_nan=False))
