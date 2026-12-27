"""X1 paired sampler and action-search audit on complete synthetic rosters."""

import hashlib
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from random import Random
from time import perf_counter

import numpy as np

from . import evaluation
from .learning_design import ABSENT, WEIGHTS, row
from .methods import METHODS, solve
from .posterior import decide, diagnose, tails
from .scale import limits, usage
from .subset import LOSSES, reference

SEED = 20270101
REPS = 100
N = 12
QUERIES = list(combinations(range(N), 2))
GRID = ((0.5, 0.05), (0.5, 0.30), (0.9, 0.05), (0.9, 0.30))
STATES = tuple(product(range(4), repeat=2))
ERROR = ((0.05, 0.10), (0.15, 0.20))
BUDGET = {"work": 10**12, "bytes": 536870912}
SAMPLING = {"chains": 4, "draws": 1024, "burn": 512}
SELECTION = {
    "profile": "standard_entity_resolution",
    "prior": {"family": "mep-v1", "lambda_ppm": 250000, "discount_ppm": 0},
}
TOL = 1e-10


def model(rows: list[dict]) -> dict:
    """Same shared prior and typed reports for every method."""
    scenarios = []
    for (q, b), weight in zip(GRID, WEIGHTS, strict=True):
        scenarios.append(
            {
                "weight": weight,
                "prior": [(q * (x == y) + (1 - q) / 4) / 4 for x, y in STATES],
                "channel_scenario": {
                    "documents": [0.0],
                    "sources": [
                        {"bad": b, "stale": 0.0, "error": rates, "absence": ABSENT}
                        for rates in ERROR
                    ],
                },
            }
        )
    return {
        "states": [
            {"versions": [{"since": 0, "fields": [{"Category": v} for v in state]}]}
            for state in STATES
        ],
        "classes": [x for x, _ in STATES],
        "scenarios": scenarios,
        "observations": {
            "schema": [
                {
                    "kind": {"Category": {"mass": [0.25] * 4}},
                    "mask": {"Mcar": {"absent": a}},
                }
                for a in ABSENT
            ],
            "rows": rows,
        },
    }


def design(
    index: int, *, namespace: str = f"{SEED}/X1"
) -> tuple[dict, list[bool], int]:
    """Draw one global scenario and return separate solver data and truth."""
    if not 0 <= index < REPS:
        raise ValueError("unregistered population")
    prefix = f"{namespace}/{index}/"
    rng = Random(
        int.from_bytes(hashlib.sha256((prefix + "population").encode()).digest(), "big")
    )
    seed = int.from_bytes(
        hashlib.sha256((prefix + "sampler").encode()).digest()[:8], "big"
    )
    t = rng.choices(range(4), weights=WEIGHTS, k=1)[0]
    q, b = GRID[t]
    z = []
    states = {}
    rows = []
    for i in range(N):
        choice = rng.randrange(3 + i)
        if choice < 3:
            label = i
            x = rng.randrange(4)
            states[i] = (x, x if rng.random() < q else rng.randrange(4))
        else:
            label = z[choice - 3]
        z.append(label)
        bad = rng.random() < b
        source = i % 2
        fields = []
        for j, value in enumerate(states[label]):
            rate = ERROR[source][j]
            if bad:
                rate = (1 + rate) / 2
            report = rng.randrange(4) if rng.random() < rate else value
            fields.append(None if rng.random() < ABSENT[j] else report)
        rows.append(row(source, fields[0], fields[1]))
    first = [r["fields"][0] for r in rows]
    request = {
        "projection": model(rows),
        "selection": SELECTION,
        "queries": QUERIES,
        "guides": [
            (i, j) for i, j in QUERIES if first[i] is not None and first[i] == first[j]
        ],
        "budget": BUDGET | SAMPLING | {"seed": seed},
    }
    return request, [z[i] == z[j] for i, j in QUERIES], t


def candidates(worlds: list[list[int]]) -> set[tuple[int, ...]]:
    """Mirror the ordered draw indices and deduplication in decision.rs."""
    if len(worlds) != 4096 or any(len(w) != N for w in worlds):
        raise ValueError("incomplete search")
    return {(0,) * N, tuple(range(N))} | {
        tuple(worlds[i * (len(worlds) - 1) // 63]) for i in range(64)
    }


def regret(best: float, restricted: float, chosen: float | None) -> tuple:
    """Retain search error on ties. Correct only rounding-sized negative gaps."""

    def delta(value, point):
        diff = value - point
        if not math.isfinite(diff) or diff <= -TOL:
            raise ArithmeticError("inconsistent action risk")
        return max(0.0, diff)

    search = delta(restricted, best)
    if chosen is None:
        return search, None, None
    selection = delta(chosen, restricted)
    total = delta(chosen, best)
    if abs(search + selection - total) >= TOL:
        raise ArithmeticError("regret decomposition")
    return search, selection, total


def interval(values: list[float | None], counts: np.ndarray) -> dict:
    """Resample entire populations and recompute each conditional denominator."""
    mask = np.array([v is not None for v in values], dtype=float)
    x = np.array([0.0 if v is None else v for v in values])
    if counts.shape != (2000, len(values)) or not np.isfinite(x).all():
        raise ValueError("invalid bootstrap data")
    denominator = counts @ mask
    valid = denominator > 0
    draws = (counts @ x)[valid] / denominator[valid]
    return {
        "n": int(mask.sum()),
        "mean": float(x.sum() / mask.sum()) if mask.any() else None,
        "valid": len(draws),
        "interval": np.quantile(draws, [0.025, 0.975]).tolist()
        if len(draws) >= 1900
        else None,
    }


def sample(data: dict, method: str, *, include_worlds: bool = False) -> dict:
    """Apply the historical gate unchanged and keep both estimators separate."""
    run = solve(data | {"method": method})
    if (
        run["origin"] != "typed_research"
        or run["publishable"]
        or run["scenario_count"] != 4
    ):
        raise ValueError("unexpected sampler")
    gate = diagnose(run, QUERIES, 4, range(8), range(8, len(QUERIES)))
    metrics = gate["metrics"]
    if (
        gate["status"] != "indeterminate"
        or gate["unmonitored"] != 0
        or len(metrics) != 73
    ):
        raise ArithmeticError("unexpected gate")
    if not any(metrics[f"scenario_{i}"]["reason"] == "constant" for i in range(4)):
        raise ArithmeticError("missing structural veto")
    actions = decide(run, gate["status"], 2.0, 1.0)
    search = candidates(run["worlds"])
    choices = {}
    for a in actions:
        if not a["abstain"] or a["publication"]:
            raise ValueError("unexpected authority")
        if a["name"] in LOSSES:
            choice = tuple(a["labels"]) if a["labels"] is not None else None
            if (choice is None and a["ties"] < 2) or (
                choice is not None and (a["ties"] != 1 or choice not in search)
            ):
                raise ArithmeticError("inconsistent decision search")
            choices[a["name"]] = choice
    diagnostic = {
        "constant": sum(m["reason"] == "constant" for m in metrics.values()),
        "undefined": sum(m["reason"] == "undefined" for m in metrics.values()),
        "threshold": sum(m["reason"] == "threshold" for m in metrics.values()),
        "passed": sum(m["valid"] for m in metrics.values()),
        "empirical_gap": gate["empirical_gap"],
        "conditional_gap": gate["conditional_gap"],
    }
    if (
        sum(diagnostic[k] for k in ("constant", "undefined", "threshold", "passed"))
        != 73
    ):
        raise ArithmeticError("unaccounted failure")
    private = {}
    if include_worlds:
        private = {
            "draws": run["worlds"],
            "sample_risks": {
                a["name"]: a["risk"] for a in actions if a["name"] in LOSSES
            },
        }
    return {
        **private,
        "search": search,
        "choices": choices,
        "diagnostic": diagnostic,
        "counts": np.bincount(np.max(run["worlds"], axis=1), minlength=N) / 4096,
        "scenarios": np.bincount(run["scenarios"], minlength=4) / 4096,
        "empirical": np.stack(tails(run, QUERIES)),
        "conditional": np.array([run["probabilities"], run["complements"]]),
    }


def trial(index: int) -> dict:
    data, y, t = design(index)
    arms = {method: sample(data, method) for method in METHODS}
    actions = sorted(set().union(*(arm["search"] for arm in arms.values())))
    target = reference(
        {
            "projection": data["projection"],
            "selection": SELECTION,
            "merge_cost": 2.0,
            "split_cost": 1.0,
            "actions": actions,
            **BUDGET,
        }
    )
    scores = dict(zip(actions, target["risks"], strict=True))
    for arm in arms.values():
        members = arm.pop("search")
        choices = arm.pop("choices")
        arm["set_size"] = len(members)
        arm["regrets"] = {}
        for j, k in enumerate(LOSSES):
            chosen = choices[k]
            risk = scores[chosen][j] if chosen is not None else None
            restricted = min(scores[a][j] for a in members)
            arm["regrets"][k] = regret(target["minimum"][j], restricted, risk)
        for key in ("counts", "scenarios"):
            tv = float(0.5 * np.abs(arm.pop(key) - target[key]).sum())
            if not 0 <= tv <= 1 + TOL:
                raise ArithmeticError("invalid discrepancy")
            arm[key + "_tv"] = tv
    return {
        "index": index,
        "scenario": t,
        "gold": y,
        "tails": [target["probabilities"], target["complements"]],
        "minimum": target["minimum"],
        "runner_up": target["runner_up"],
        "arms": arms,
    }


def risk_report(arms: list[dict], loss: str, counts: np.ndarray) -> dict:
    differences = [a["regrets"][loss] for a in arms]
    s, e, total = zip(*differences, strict=True)
    unique = [x if r is not None else None for x, r in zip(s, total, strict=True)]
    return {
        "search": interval(list(s), counts),
        "search_unique": interval(unique, counts),
        "selection_unique": interval(list(e), counts),
        "total_unique": interval(list(total), counts),
        "missed": sum(x > TOL for x in s),
        "misordered": sum(x is not None and x > TOL for x in e),
    }


def scored(y: np.ndarray, values: np.ndarray) -> dict:
    return evaluation.scores(
        y.ravel(), values[:, 0, :].ravel(), values[:, 1, :].ravel()
    )


def aggregate(
    method: str,
    results: list[dict],
    counts: np.ndarray,
    y: np.ndarray,
    target: np.ndarray,
) -> dict:
    arms = [r["arms"][method] for r in results]
    diagnostics = [a["diagnostic"] for a in arms]
    report = {
        "status": "indeterminate",
        "runs": len(arms),
        "diagnostics": {
            k: sum(d[k] for d in diagnostics)
            for k in ("constant", "undefined", "threshold", "passed")
        },
        "mean_distinct_actions": float(np.mean([a["set_size"] for a in arms])),
        "risk": {loss: risk_report(arms, loss, counts) for loss in LOSSES},
    }
    for k in ("counts_tv", "scenarios_tv"):
        report[k] = interval([a[k] for a in arms], counts)
    for k in ("empirical", "conditional"):
        values = np.stack([a[k] for a in arms])
        gap = [d[k + "_gap"] for d in diagnostics]
        diff = np.abs(values[:, 0] - target[:, 0])
        zero = values == 0
        report[k] = {
            "max_gap": max(gap),
            "excessive_runs": sum(x > 0.10 for x in gap),
            "mean_absolute_error": interval(diff.mean(axis=1).tolist(), counts),
            "max_absolute_error": float(diff.max()),
            "zero_tails": int(zero.sum()),
            "zero_true_outcomes": int(np.sum(np.where(y, zero[:, 0], zero[:, 1]))),
            "max_reference_on_zero": float(target[zero].max()) if zero.any() else None,
            "scores": scored(y, values),
        }
    return report


def run() -> dict:
    """Aggregate all 100 independent rosters and discard internal private outputs."""
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(trial, range(REPS)))
    if [r["index"] for r in results] != list(range(REPS)):
        raise ArithmeticError("missing populations")
    counts = np.random.default_rng(SEED).multinomial(
        REPS, np.full(REPS, 1 / REPS), size=2000
    )
    y = np.array([r["gold"] for r in results])
    target = np.array([r["tails"] for r in results])
    if not (target > 0).all():
        raise ArithmeticError("missing positive probability")
    best = np.array([r["minimum"] for r in results])
    next_best = np.array([r["runner_up"] for r in results])
    return {
        "protocol": "X1",
        "replicates": REPS,
        "seed": SEED,
        "resamples": len(counts),
        "scenarios": np.bincount(
            [r["scenario"] for r in results], minlength=4
        ).tolist(),
        "roster": N,
        "queries": len(QUERIES),
        "critical": 8,
        "budget": BUDGET | SAMPLING,
        "selection": SELECTION,
        "reference": {
            "scores": scored(y, target),
            "risks": {
                k: {
                    "mean": float(best[:, i].mean()),
                    "ties": int(np.sum(next_best[:, i] - best[:, i] <= 1e-12)),
                }
                for i, k in enumerate(LOSSES)
            },
        },
        "methods": {k: aggregate(k, results, counts, y, target) for k in METHODS},
        "status": "indeterminate",
        "publication": False,
        "eligible": False,
        "abstain": True,
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private X1 study failed", file=sys.stderr)
    start = perf_counter()
    report = run()
    report.update(
        worker=limits(), seconds=perf_counter() - start, usage={"parent": usage()}
    )
    print(json.dumps(report, allow_nan=False))
