"""Direct X1 verification at the twelve-row cap, outside production inference."""

import json
import math
import sys
from itertools import product
from time import perf_counter

import numpy as np
from scipy.special import xlogy

from .scale import usage
from .subset import reference
from .subset_study import design
from .test_subset import distance

N = 12
SIZE = 1 << N
WORLDS = 4213597
CHUNK = 32768


def partitions() -> np.ndarray:
    """One bit mask per occupied slot. Add each new element once in every legal slot."""
    previous = np.zeros((1, N), dtype=np.uint16)
    for i in range(N):
        # Extend into each occupied slot or the first free one. An extension
        # at slot j>0 requires that slot j-1 was occupied before the move.
        count = len(previous) + int(np.count_nonzero(previous))
        if count > WORLDS:
            raise ArithmeticError("enumeration budget")
        expanded = np.empty((count, N), dtype=np.uint16)
        start = 0
        for slot in range(i + 1):
            rows = previous if slot == 0 else previous[previous[:, slot - 1] != 0]
            stop = start + len(rows)
            expanded[start:stop] = rows
            expanded[start:stop, slot] |= 1 << i
            start = stop
        if start != count:
            raise ArithmeticError("extension count")
        previous = expanded
    if len(previous) != WORLDS:
        raise ArithmeticError("incomplete partition list")
    return previous


def factors(rows: list[dict]) -> np.ndarray:
    """Integrate each of the 16 paths by direct products with the declared masks."""
    states = list(product(range(4), repeat=2))
    member = ((np.arange(SIZE)[:, None] >> np.arange(N)) & 1).astype(bool)
    result = []
    for q, b in product((0.50, 0.90), (0.05, 0.30)):
        total = np.zeros(SIZE)
        for x, y in states:
            joint = (q * (x == y) + (1 - q) / 4) / 4
            mass = np.full(SIZE, joint)
            for i, row in enumerate(rows):
                emission = 0.0
                for failure, weight in enumerate((1 - b, b)):
                    for j, truth in enumerate((x, y)):
                        observed = row["fields"][j]
                        absent = (0.05, 0.10)[j]
                        error = ((0.05, 0.10), (0.15, 0.20))[row["source"]][j]
                        if failure:
                            error = (1 + error) / 2
                        weight *= (
                            absent
                            if observed is None
                            else (1 - absent)
                            * (
                                (1 - error) * (truth == observed["Category"])
                                + error / 4
                            )
                        )
                    emission += weight
                mass[member[:, i]] *= emission
            total += mass
        total[0] = 1.0
        result.append(total)
    return np.array(result)


def posterior(worlds: np.ndarray, rows: list[dict]):
    size = np.bitwise_count(np.arange(SIZE))
    likelihood = factors(rows)
    prior = np.array([1.0 if s == 0 else 3 * math.factorial(int(s) - 1) for s in size])
    denom = math.prod(range(3, 3 + N))
    prior_total = 0.0
    scenarios = np.zeros(4)
    counts = np.zeros(N + 1)
    blocks = np.zeros(SIZE)
    for start in range(0, WORLDS, CHUNK):
        w = worlds[start : start + CHUNK]
        baseline = prior[w].prod(axis=1) / denom
        prior_total += float(baseline.sum())
        z = np.zeros(len(w))
        for t, weight in enumerate((0.15, 0.25, 0.25, 0.35)):
            conditional = baseline * weight * likelihood[t, w].prod(axis=1)
            scenarios[t] += conditional.sum()
            z += conditional
        counts += np.bincount(np.count_nonzero(w, axis=1), weights=z, minlength=N + 1)
        blocks += np.bincount(w.ravel(), weights=z.repeat(N), minlength=SIZE)
    distance(prior_total, 1.0)
    total = scenarios.sum()
    blocks[0] = 0.0
    return blocks / total, counts[1:] / total, scenarios / total, math.log(total)


def costs(masses: np.ndarray):
    """Use entropy minus twice mutual information and the pairwise Binder formula."""
    index = np.arange(SIZE)
    size = np.bitwise_count(index)
    membership = (index[:, None] & (1 << np.arange(N))) != 0
    i, j = np.triu_indices(N, k=1)
    both = membership[:, i] & membership[:, j]
    same = masses @ both
    separate = masses @ (membership[:, i] & ~membership[:, j])
    p = size / N
    entropy = -xlogy(p, p)
    information = np.zeros(SIZE)
    for start in range(1, SIZE, 128):
        part = index[start : start + 128, None]
        overlap = np.bitwise_count(part & index[None, 1:]) / N
        ratio = overlap / (p[part] * p[None, 1:])
        information[start : start + len(part)] = xlogy(overlap, ratio) @ masses[1:]
    table = np.array(
        [
            both @ (separate - same) / len(i),
            both @ (2 * separate - same) / len(i),
            (entropy - 2 * information) / math.log(N),
        ]
    )
    constant = np.array([same.mean(), same.mean(), (entropy @ masses) / math.log(N)])
    return same, separate, table, constant


def run() -> dict:
    # First prespecified synthetic roster. No selection using scoring outcomes.
    data, _, _ = design(0)
    worlds = partitions()
    blocks, count, scenario, log_mass = posterior(
        worlds, data["projection"]["observations"]["rows"]
    )
    yes, no, table, constant = costs(blocks)
    best = np.full((3, 2), np.inf)
    for start in range(0, WORLDS, CHUNK):
        w = worlds[start : start + CHUNK]
        values = table[:, w].sum(axis=2) + constant[:, None]
        best = np.partition(np.column_stack((best, values)), 1, axis=1)[:, :2].copy()
    offsets = np.linspace(0, len(worlds) - 1, 512, dtype=int)
    actions = []
    for masks in worlds[offsets]:
        actions.append(
            [
                next(j for j, mask in enumerate(masks) if int(mask) & (1 << i))
                for i in range(N)
            ]
        )
    risk = table[:, worlds[offsets]].sum(axis=2).T + constant
    target = reference(
        {
            "projection": data["projection"],
            "selection": data["selection"],
            "merge_cost": 2.0,
            "split_cost": 1.0,
            "work": 10**12,
            "bytes": 536870912,
            "actions": actions,
        }
    )
    errors = {
        k: distance(target[k], expected)
        for k, expected in (
            ("log_evidence", log_mass),
            ("probabilities", yes),
            ("complements", no),
            ("scenarios", scenario),
            ("counts", count),
            ("minimum", best[:, 0]),
            ("runner_up", best[:, 1]),
            ("risks", risk),
        )
    }
    return {
        "protocol": "X1",
        "roster": N,
        "index": 0,
        "worlds": len(worlds),
        "actions": len(actions),
        "errors": errors,
        "max_error": max(errors.values()),
        "publication": False,
        "eligible": False,
        "abstain": True,
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print(
        "private twelve-row oracle failed", file=sys.stderr
    )
    start = perf_counter()
    result = run()
    result.update(seconds=perf_counter() - start, usage=usage())
    print(json.dumps(result, allow_nan=False))
