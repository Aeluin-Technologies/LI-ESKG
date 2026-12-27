"""I1 scale control. Aggregate private queries, no truth-based selection."""

import json
import sys
from time import perf_counter

import numpy as np

from .independent import CAP, DRAWS, PRIVATE
from .independent_audit import run
from .methods import PRIORS
from .scale import SEED, F, M, N, guides, limits, sample, usage
from .subset_study import BUDGET, SAMPLING

INDEXED_BUDGET = BUDGET | SAMPLING | {"seed": SEED, "work": 10**11}


def compare(n: int) -> dict:
    if n not in (504, 864, N):
        raise ValueError("unregistered scale")
    start = perf_counter()
    worker = limits()
    rows, projection = sample(n)
    prepared = perf_counter()
    maximum = M if n == N else 8000
    edges = guides(rows, maximum)
    data = {
        "queries": edges[:: maximum // 16],
        "guides": edges,
        "projection": projection,
        "selection": {"profile": "custom_partition_model", "prior": PRIORS[2]},
        "budget": INDEXED_BUDGET,
    }
    indexed = perf_counter()
    common = indexed - start
    runs = {}
    usage_by_arm = {}
    for method in ("direct", "indexed_collapsed"):
        before = perf_counter()
        runs[method] = run(data, method)
        runs[method]["including_setup_seconds"] = common + perf_counter() - before
        usage_by_arm[method] = usage()
    delta = {}
    for key in ("conditional", "empirical"):
        estimates = [r.pop(key, None) for r in runs.values()]
        if all(a is not None for a in estimates):
            direct, indexed_estimate = estimates
            diff = np.abs(direct - indexed_estimate)
            delta[key] = {
                "max": diff.max(axis=1).tolist(),
                "mean": diff.mean(axis=1).tolist(),
            }
    return {
        "protocol": "I1",
        "n": n,
        "queries": len(data["queries"]),
        "critical": 4,
        "guides": len(edges),
        "fields": F,
        "sources": F,
        "budget": data["budget"],
        "direct_budget": BUDGET,
        "direct_draws": DRAWS,
        "cap": CAP,
        "methods": runs,
        "absolute_difference": delta,
        "worker": worker,
        "usage": {"cumulative": usage_by_arm, **usage()},
        "prepare_seconds": prepared - start,
        "index_seconds": indexed - prepared,
        "seconds": perf_counter() - start,
        "status": "indeterminate",
        **PRIVATE,
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private I1 scale failed", file=sys.stderr)
    print(json.dumps(compare(int(sys.argv[1])), allow_nan=False))
