"""I1 paired controls, exact targets and aggregate-only release."""

import json
import multiprocessing
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from .independent import ARMS, CAP, DRAWS, PRIVATE, RUNS, SEED, design, oracle
from .independent_audit import FAMILY, LIMIT, run
from .methods import METHODS
from .pair_diagnostics import EXTREMA
from .scale import limits, usage
from .subset_study import BUDGET, SAMPLING, interval, scored

ALL = (*METHODS, "direct")
KINDS = ("empirical", "conditional")
CHECKS = (*KINDS, "scenario", "stopping")


def trial(task: tuple[str, int]) -> dict:
    arm, index = task
    data, gold, s = design(arm, index)
    ref = oracle(data)
    return {
        "index": index,
        "scenario": s,
        "gold": gold,
        "target": np.asarray([ref["probabilities"], ref["complements"]]),
        "runs": {k: run(data, k, ref) for k in ALL},
    }


def checks(rows: list[dict]) -> dict:
    completed = [x for x in rows if "audit" in x]
    groups = {}
    for k in CHECKS:
        stats = [v["audit"][k] for v in completed]
        groups[k] = {
            "tested": sum(x["size"] for x in stats),
            "failed": sum(x["failed"] for x in stats),
            "minimum": min((x["minimum"] for x in stats), default=None),
        }
    tested = sum(v["tested"] for v in groups.values())
    failed = sum(v["failed"] for v in groups.values())
    return {
        "family": FAMILY,
        "threshold": LIMIT,
        "tests": groups,
        "tested": tested,
        "missing": FAMILY // 2 - tested,
        "failed": failed,
        "attempts": sum(v["attempts"] for v in completed),
        "generated": sum(v["generated"] for v in completed),
        "accepted": DRAWS * len(completed),
        "theoretical_min": min((v["audit"]["rate"] for v in completed), default=None),
        "theoretical_max": max((v["audit"]["rate"] for v in completed), default=None),
        **{
            k: max((v[k] for v in completed), default=None)
            for k in ("empirical_se", "conditional_se")
        },
    }


def summarize(
    rows: list[dict], gold: np.ndarray, target: np.ndarray, counts: np.ndarray
) -> dict:
    ok = [v for v in rows if "failure" not in v]
    diagnostics = [v["diagnostics"] for v in ok]
    result = {
        "attempted": len(rows),
        "completed": len(ok),
        "failures": {
            k: sum(v.get("failure") == k for v in rows)
            for k in ("exhausted", "numeric", "solver")
        },
        "diagnostics": {
            "indeterminate": sum(d["status"] == "indeterminate" for d in diagnostics),
            **{
                key: sum(d[key] for d in diagnostics)
                for key in ("passed", "constant", "threshold", "undefined")
            },
            **{
                key: op(
                    (d[key] for d in diagnostics if d[key] is not None), default=None
                )
                for key, op in (
                    EXTREMA | {"empirical_gap": max, "conditional_gap": max}
                ).items()
            },
        },
        "seconds": {
            k: sum(x[k] for x in values)
            for k, values in (("sampler_seconds", rows), ("diagnostic_seconds", ok))
        },
    }
    if len(ok) == RUNS:
        for key in KINDS:
            estimate = np.stack([r[key] for r in rows])
            delta = estimate - target
            result[key] = {
                "scores": scored(gold, estimate),
                "worst": np.max(np.abs(delta), axis=(0, 2)).tolist(),
                "mae": interval(np.abs(delta).mean(axis=(1, 2)).tolist(), counts),
                "mse": interval(np.square(delta).mean(axis=(1, 2)).tolist(), counts),
            }
    return result


def compare(arm: str) -> dict:
    start = perf_counter()
    if arm not in ARMS:
        raise ValueError("invalid experiment")
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        trials = list(pool.map(trial, ((arm, i) for i in range(RUNS))))
    if [r["index"] for r in trials] != list(range(RUNS)):
        raise ArithmeticError("incomplete populations")
    counts = np.random.default_rng(SEED).multinomial(
        RUNS, np.full(RUNS, 1 / RUNS), size=2000
    )
    gold = np.stack([r["gold"] for r in trials])
    target = np.stack([r["target"] for r in trials])
    result = {}
    for name in ALL:
        rows = [r["runs"][name] for r in trials]
        method = summarize(rows, gold, target, counts)
        if name != "direct":
            contrasts = {}
            for key in KINDS:
                paired = []
                for roster, win, baseline in zip(
                    trials, (r["runs"]["direct"] for r in trials), rows, strict=True
                ):
                    y = roster["target"]
                    paired.append(
                        None
                        if key not in win or key not in baseline
                        else float(
                            np.mean((win[key] - y) ** 2 - (baseline[key] - y) ** 2)
                        )
                    )
                contrasts[key] = interval(paired, counts)
            method["direct_minus_method_mse"] = contrasts
        result[name] = method
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "protocol": "I1",
        "arm": arm,
        "seed": SEED,
        "replicates": RUNS,
        "n": 12,
        "queries": 66,
        "critical": 4,
        "budget": BUDGET | SAMPLING,
        "direct_draws": DRAWS,
        "cap": CAP,
        "resamples": len(counts),
        "reference": scored(gold, target),
        "methods": result,
        "scenarios": np.bincount([r["scenario"] for r in trials], minlength=2).tolist(),
        "verification": checks([r["runs"]["direct"] for r in trials]),
        "worker": limits(),
        "seconds": perf_counter() - start,
        "usage": {
            "parent": usage(),
            "children_cpu": children.ru_utime + children.ru_stime,
            "largest_child_rss_kib": children.ru_maxrss,
            "child_inputs": children.ru_inblock,
            "child_outputs": children.ru_oublock,
        },
        "status": "indeterminate",
        **PRIVATE,
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private I1 comparison failed", file=sys.stderr)
    print(json.dumps(compare(sys.argv[1]), allow_nan=False))
