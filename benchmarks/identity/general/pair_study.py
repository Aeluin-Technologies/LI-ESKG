"""Paired X3 precision audit. Reduce each private trace before the next run."""

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from .methods import METHODS, solve
from .pair_condition import integrate
from .pair_diagnostics import combine, contrast, screen
from .posterior import diagnose, tails
from .scale import limits, usage
from .subset import reference
from .subset_study import (
    BUDGET,
    QUERIES,
    REPS,
    SAMPLING,
    SELECTION,
    N,
    design,
    interval,
    scored,
)

SEED = 20270103
ESTIMATORS = ("empirical", "within", "joint")


def arm(data: dict, method: str, target: np.ndarray) -> dict:
    start = perf_counter()
    run = solve(data | {"method": method})
    solve_time = perf_counter() - start
    if (
        run["origin"] != "typed_research"
        or run["publishable"] is not False
        or run["scenario_count"] != 4
        or len(run["worlds"]) != 4096
    ):
        raise ValueError("unapproved sample")
    gate = diagnose(run, QUERIES, 4, range(8), range(8, len(QUERIES)))
    metrics = gate["metrics"]
    if (
        gate["unmonitored"] != 0
        or gate["status"] != "indeterminate"
        or gate["publication"]
        or len(metrics) != 73
        or not any(metrics[f"scenario_{i}"]["reason"] == "constant" for i in range(4))
    ):
        raise ArithmeticError("lost structural veto")
    original = {
        reason: sum(item["reason"] == reason for item in metrics.values())
        for reason in ("undefined", "threshold", "constant")
    }
    start = perf_counter()
    series = integrate(data, run["worlds"], QUERIES)
    elapsed = perf_counter() - start
    stats = screen(series, target.T)
    return {
        "sampler_seconds": solve_time,
        "processing_seconds": elapsed,
        "original": original
        | {
            "passed": sum(bool(v["valid"]) for v in metrics.values()),
            "empirical_gap": gate["empirical_gap"],
            "conditional_gap": gate["conditional_gap"],
        },
        "diagnostics": stats,
        "empirical": np.asarray(tails(run, QUERIES)),
        "within": np.array([run["probabilities"], run["complements"]]),
        "joint": series.mean(axis=0).T,
    }


def trial(index: int) -> dict:
    data, gold, t = design(index, namespace=f"{SEED}/X3")
    ref = reference(
        {
            "projection": data["projection"],
            "selection": data["selection"],
            "merge_cost": 2.0,
            "split_cost": 1.0,
            "actions": [],
            **BUDGET,
        }
    )
    target = np.array([ref["probabilities"], ref["complements"]])
    return {
        "index": index,
        "scenario": t,
        "gold": gold,
        "target": target,
        "arms": {method: arm(data, method, target) for method in METHODS},
    }


def aggregate(
    runs: list[dict], gold: np.ndarray, target: np.ndarray, counts: np.ndarray
) -> dict:
    values = {}
    mse = {}
    for key in ESTIMATORS:
        estimates = np.array([r[key] for r in runs])
        delta = np.abs(estimates[:, 0, :] - target[:, 0, :])
        mse[key] = (delta**2).mean(axis=1)
        values[key] = {
            "scores": scored(gold, estimates),
            "zero_tails": int((estimates == 0).sum()),
            "mae": interval(delta.mean(axis=1).tolist(), counts),
            "worst": float(delta.max()),
            "mse": interval(mse[key].tolist(), counts),
        }
    legacy = {
        k: (max if k.endswith("_gap") else sum)(r["original"][k] for r in runs)
        for k in runs[0]["original"]
    }
    return {
        "runs": len(runs),
        "indeterminate": len(runs),
        "original": legacy,
        "diagnostics": combine([r["diagnostics"] for r in runs]),
        "all_pairs_passed": sum(
            r["diagnostics"]["passed"] == len(QUERIES) for r in runs
        ),
        "estimators": values,
        "joint_minus": {
            k: contrast(mse["joint"] - mse[k], counts) for k in ("empirical", "within")
        },
        **{
            k: sum(r[k] for r in runs)
            for k in ("sampler_seconds", "processing_seconds")
        },
    }


def study() -> dict:
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(trial, range(REPS)))
    if [r["index"] for r in results] != list(range(REPS)):
        raise ArithmeticError("incomplete populations")
    counts = np.random.default_rng(SEED).multinomial(
        REPS, np.full(REPS, 1 / REPS), size=2000
    )
    gold = np.array([r["gold"] for r in results])
    target = np.array([r["target"] for r in results])
    return {
        "protocol": "X3",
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
        "reference": scored(gold, target),
        "methods": {
            name: aggregate([r["arms"][name] for r in results], gold, target, counts)
            for name in METHODS
        },
        "status": "indeterminate",
        "publication": False,
        "eligible": False,
        "abstain": True,
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private X3 comparison failed", file=sys.stderr)
    start = perf_counter()
    report = study()
    report.update(
        worker=limits(), seconds=perf_counter() - start, usage={"parent": usage()}
    )
    print(json.dumps(report, allow_nan=False))
