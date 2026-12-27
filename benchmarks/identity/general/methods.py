"""Matched finite-law controls. These synthetic tables confer no authority."""

from __future__ import annotations

import json
import math
from itertools import combinations
from time import perf_counter

import licorne
import numpy as np

from .posterior import decide, diagnose, tails

PRIORS = (
    {"family": "ep-v1", "theta_ppm": 1000000, "discount_ppm": 0},
    {"family": "ep-v1", "theta_ppm": 1500000, "discount_ppm": 300000},
    {"family": "mep-v1", "lambda_ppm": 1000000, "discount_ppm": 0},
    {"family": "esc-geometric-v1", "success_ppm": 600000},
    {"family": "kolchin-geometric-v1", "rate_ppm": 700000, "success_ppm": 600000},
)
METHODS = ("auxiliary", "partial", "collapsed", "uniform_split", "guided_split")


def request(n: int, prior: dict = PRIORS[2]) -> dict:
    """Two distinct typed binary-pair channels, projected as log tables."""
    if not 2 <= n <= 8:
        raise ValueError("oracle roster")
    # Two equal-quality reports per entity are plausible, while the
    # observation grouping itself has no force in the posterior.
    reported = (0, 1, 1, 3, 2, 0, 3, 0)[:n]
    scenarios = []
    for weight, noise, base in (
        (0.35, 0.2, [0.4, 0.1, 0.1, 0.4]),
        (0.65, 0.35, [0.25] * 4),
    ):
        rows = []
        for x in reported:
            logs = []
            for h in range(4):
                errors = (x ^ h).bit_count()
                logs.append(
                    errors * math.log(noise) + (2 - errors) * math.log1p(-noise)
                )
            rows.append(logs)
        scenarios.append({"weight": weight, "prior": base, "log_mass": rows})
    pairs = list(combinations(range(n), 2))
    return {
        "selection": {"profile": "custom_partition_model", "prior": prior},
        "classes": [0, 0, 1, 1],
        "scenarios": scenarios,
        "queries": pairs,
        "guides": [(i, j) for i, j in pairs if reported[i] == reported[j]],
        "budget": {
            "chains": 4,
            "burn": 512,
            "draws": 1024,
            "seed": 20261227,
            "work": 10**12,
            "bytes": 536870912,
        },
        "method": "exact",
    }


def solve(req: dict) -> dict:
    """Call the Rust core on a public or synthetic research projection."""
    return json.loads(
        licorne.general_infer(json.dumps(req, separators=(",", ":"), allow_nan=False))
    )


def compare(req: dict) -> dict:
    """Vary the sampler only. Include failed runs in the denominator."""
    truth = solve(req | {"method": "exact"})
    pairs = req["queries"]
    target = tails(truth, pairs)[0]
    table = {}
    for method in METHODS:
        start = perf_counter()
        try:
            run = solve(req | {"method": method})
        except ValueError:
            table[method] = {
                "status": "indeterminate",
                "failure": "solver",
                "publication": False,
            }
            continue
        elapsed = perf_counter() - start
        p, q = tails(run, pairs)
        monitors = diagnose(run, pairs, 4, [0], list(range(1, len(pairs))))
        actions = decide(run, monitors["status"], 2.0, 1.0)
        table[method] = {
            "elapsed_seconds": elapsed,
            "status": monitors["status"],
            "publication": False,
            "empirical_gap": monitors.get("empirical_gap"),
            "conditional_gap": run["max_gap"],
            "max_error": float(np.abs(p - target).max()),
            "max_complement_error": float(
                np.abs(q - np.array(truth["complements"])).max()
            ),
            "conditional_max_error": float(np.abs(run["probabilities"] - target).max()),
            "failed_traces": sum(
                not v["valid"] for v in monitors.get("metrics", {}).values()
            ),
            "traces": len(monitors.get("metrics", {})),
            "diagnostics": monitors.get("metrics", {}),
            "transitions": {
                k: run[k]
                for k in (
                    "proposed_merges",
                    "proposed_splits",
                    "accepted_merges",
                    "accepted_splits",
                )
            },
            "decisions": [
                {k: d[k] for k in ("name", "risk", "ties", "abstain", "search")}
                for d in actions
            ],
        }
    return {
        "prior": req["selection"]["prior"],
        "budget": req["budget"],
        "results": table,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "law": "two-bit-synthetic-v2",
                "n": 8,
                "comparisons": [compare(request(8, prior)) for prior in PRIORS],
            },
            allow_nan=False,
        )
    )
