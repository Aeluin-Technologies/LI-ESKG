"""X2. Compare restricted and global actions on the same simulated draws."""

import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from .methods import METHODS
from .scale import limits, usage
from .subset import LOSSES, minimize, reference
from .subset_study import (
    BUDGET,
    QUERIES,
    REPS,
    SAMPLING,
    SELECTION,
    TOL,
    N,
    design,
    interval,
    regret,
    sample,
)

SEED = 20270102


def fresh(index: int) -> tuple[dict, list[bool], int]:
    return design(index, namespace=f"{SEED}/X2")


def direct(draws: np.ndarray, choice: tuple[int, ...]) -> np.ndarray:
    """Rescore an action against each draw via pair and conditional entropy sums."""
    action = np.asarray(choice)
    d, n = draws.shape
    if len(choice) != n or d == 0:
        raise ArithmeticError("incomplete action")
    fp = fn = 0
    vi = 0.0
    for i, label in enumerate(choice):
        a = action == label
        b = draws == draws[:, [i]]
        c = (a & b).sum(axis=1)
        fp += int((a & ~b).sum())
        fn += int((~a & b).sum())
        vi += float(np.log((int(a.sum()) * b.sum(axis=1)) / (c * c)).sum())
    pairs = d * n * (n - 1)
    return np.array(
        [(fp + fn) / pairs, (2 * fp + fn) / pairs, vi / (d * n * math.log(n))]
    )


def pair(
    best: float,
    restricted: float,
    r: float | None,
    g: float | None,
    delta: float,
    outside: bool,
) -> dict:
    """Preserve both conditioning events. Always count a missing exact optimum."""
    if not math.isfinite(delta) or delta >= TOL:
        raise ArithmeticError("empirical optimum exceeds restricted risk")
    search, ranking, local = regret(best, restricted, r)
    _, _, full = regret(best, best, g)
    both = r is not None and g is not None
    diff = g - r if both else None
    if both and (not math.isfinite(diff) or abs(full - search - ranking - diff) >= TOL):
        raise ArithmeticError("paired decomposition")
    return {
        "search": search,
        "ranking": ranking,
        "restricted_unique": local,
        "global_unique": full,
        "restricted": local if both else None,
        "global": full if both else None,
        "paired_search": search if both else None,
        "paired_ranking": ranking if both else None,
        "empirical_difference": delta if both else None,
        "exact_difference": diff,
        "outside": both and outside,
    }


def compare(arm: dict, scores: dict, minimum: list[float]) -> dict:
    """Independent sample rescoring is separate from exact posterior evaluation."""
    draws = np.asarray(arm["draws"])
    rescored = {}
    discrepancy = 0.0
    rows = {}
    for j, key in enumerate(LOSSES):
        r, g = arm["choices"][key], arm["global"][key]
        restricted = arm["sample_risks"][key]
        optimum = arm["optima"][j]
        for choice, risk in ((r, restricted), (g, optimum)):
            if choice is None:
                continue
            if choice not in rescored:
                rescored[choice] = direct(draws, choice)
            error = abs(float(rescored[choice][j]) - risk)
            if not error < TOL:
                raise ArithmeticError("inconsistent empirical score")
            discrepancy = max(discrepancy, error)
        if g in arm["search"] and r is not None and r != g:
            raise ArithmeticError("inconsistent unique solutions")
        rows[key] = pair(
            minimum[j],
            min(scores[a][j] for a in arm["search"]),
            scores[r][j] if r is not None else None,
            scores[g][j] if g is not None else None,
            optimum - restricted,
            g not in arm["search"],
        )
    return {"rows": rows, "diagnostic": arm["diagnostic"], "error": discrepancy}


def trial(index: int) -> dict:
    data, _, scenario = fresh(index)
    arms = {}
    candidates = set()
    for method in METHODS:
        arm = sample(data, method, include_worlds=True)
        result = minimize(arm["draws"])
        arm["global"] = {
            key: tuple(a) if a is not None else None
            for key, a in zip(LOSSES, result["labels"], strict=True)
        }
        arm["optima"] = result["minimum"]
        candidates.update(arm["search"])
        candidates.update(a for a in arm["global"].values() if a is not None)
        arms[method] = arm
    if len(candidates) > 345:
        raise ArithmeticError("excessive actions")
    actions = sorted(candidates)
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
    return {
        "index": index,
        "scenario": scenario,
        "arms": {k: compare(arm, scores, target["minimum"]) for k, arm in arms.items()},
    }


def summarize(rows: list[dict], counts: np.ndarray) -> dict:
    """Recompute every eligible denominator with the same bootstrap matrix."""
    strata = {"both_tied": 0, "restricted_tied": 0, "global_tied": 0, "unique": 0}
    outcomes = {"better": 0, "worse": 0, "equal": 0}
    for row in rows:
        a, b = row["restricted_unique"] is None, row["global_unique"] is None
        if a or b:
            key = (
                "both_tied" if a and b else ("restricted_tied" if a else "global_tied")
            )
            strata[key] += 1
        else:
            strata["unique"] += 1
            d = row["exact_difference"]
            outcomes["better" if d < -TOL else ("worse" if d > TOL else "equal")] += 1
    means = {
        k: interval([r[k] for r in rows], counts) for k in rows[0] if k != "outside"
    }
    if (
        sum(strata.values()) != len(rows)
        or sum(outcomes.values()) != strata["unique"]
        or means["restricted_unique"]["n"] != strata["unique"] + strata["global_tied"]
        or means["global_unique"]["n"] != strata["unique"] + strata["restricted_tied"]
        or any(
            means[k]["n"] != strata["unique"]
            for k in (
                "global",
                "restricted",
                "paired_search",
                "paired_ranking",
                "empirical_difference",
                "exact_difference",
            )
        )
    ):
        raise ArithmeticError("tie accounting")
    return {
        "strata": strata,
        "outcomes": outcomes,
        "outside": sum(r["outside"] for r in rows),
        "missed": sum(r["search"] > TOL for r in rows),
        "misordered": sum(
            r["ranking"] is not None and r["ranking"] > TOL for r in rows
        ),
        **means,
    }


def aggregate(arms: list[dict], counts: np.ndarray) -> dict:
    diag = [arm["diagnostic"] for arm in arms]
    return {
        "runs": len(arms),
        "status": "indeterminate",
        "max_rescore_error": max(arm["error"] for arm in arms),
        "diagnostics": {
            k: sum(item[k] for item in diag)
            for k in ("constant", "undefined", "threshold", "passed")
        },
        "gaps": {
            k: {
                "excessive_runs": sum(item[k] > 0.10 for item in diag),
                "maximum": max(item[k] for item in diag),
            }
            for k in ("empirical_gap", "conditional_gap")
        },
        "risk": {
            k: summarize([arm["rows"][k] for arm in arms], counts) for k in LOSSES
        },
    }


def run() -> dict:
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(trial, range(REPS)))
    if [r["index"] for r in results] != list(range(REPS)):
        raise ArithmeticError("missing populations")
    counts = np.random.default_rng(SEED).multinomial(
        REPS, np.full(REPS, 1 / REPS), size=2000
    )
    return {
        "protocol": "X2",
        "seed": SEED,
        "replicates": REPS,
        "resamples": len(counts),
        "scenarios": np.bincount(
            [r["scenario"] for r in results], minlength=4
        ).tolist(),
        "roster": N,
        "queries": len(QUERIES),
        "critical": 8,
        "budget": BUDGET | SAMPLING,
        "selection": SELECTION,
        "methods": {
            k: aggregate([r["arms"][k] for r in results], counts) for k in METHODS
        },
        "status": "indeterminate",
        "publication": False,
        "eligible": False,
        "abstain": True,
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private X2 study failed", file=sys.stderr)
    start = perf_counter()
    report = run()
    report.update(
        worker=limits(), seconds=perf_counter() - start, usage={"parent": usage()}
    )
    print(json.dumps(report, allow_nan=False))
