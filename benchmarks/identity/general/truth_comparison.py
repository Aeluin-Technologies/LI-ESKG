"""T2 fixed-target scientific extension for the authorized synthetic T1 case."""

from __future__ import annotations

import json
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.stats import t as student

from . import truth_methods as t1
from .methods import solve

SEED = 20270111
TRIALS = 24
N = 8
PAIRS = list(combinations(range(N), 2))
RING = [(i, j) for i, j in PAIRS if j - i in (1, N - 1)]
KERNELS = (
    "collapsed",
    "partial",
    "uniform_split",
    "auxiliary",
    "guided_split",
    "indexed_collapsed",
)
CRITICAL = float(student.ppf(0.975, TRIALS - 1))


def budget() -> dict:
    return {
        "chains": 4,
        "burn": 512,
        "draws": 1024,
        "seed": SEED,
        "work": 100_000_000_000,
        "bytes": 536870912,
    }


def design():
    """Independent children across trials, common random numbers within each pair."""
    for k, child in enumerate(np.random.SeedSequence(SEED).spawn(TRIALS)):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, k]))
        yield child, tuple(int(i) for i in rng.permutation(N))


def reordered(
    base: t1._Support, scenarios: list[dict], order: tuple[int, ...]
) -> tuple[t1._Support, np.ndarray]:
    """The returned index maps a permuted support position to its natural position."""
    if len(order) != N or sorted(order) != list(range(N)):
        raise ValueError("invalid permutation")
    moved = [
        case | {"log_mass": [case["log_mass"][i] for i in order]} for case in scenarios
    ]
    support = t1._support(moved, PAIRS, N)
    reverse = np.argsort(order)
    back = []
    for restored in support.worlds[:, reverse].tolist():
        ids = {}
        canonical = tuple(ids.setdefault(s, len(ids)) for s in restored)
        back.append(base.indices[canonical])
    if len(set(back)) != len(base.worlds):
        raise ArithmeticError("support mapping")
    return support, np.asarray(back)


def _distance(
    base: t1._Support, estimate: np.ndarray, truth: np.ndarray
) -> dict[str, float]:
    delta = estimate.sum(axis=0) - truth.sum(axis=0)
    by_count = np.bincount(base.worlds.max(axis=1), weights=delta)
    return {
        **t1._errors(base, estimate, truth),
        "partition_tv": float(0.5 * np.abs(delta).sum()),
        "max_partition_error": float(np.abs(delta).max()),
        "block_count_tv": float(0.5 * np.abs(by_count).sum()),
    }


def _summaries(rows: list[dict[str, float]]) -> dict:
    if (
        len(rows) != TRIALS
        or not rows[0]
        or any(row.keys() != rows[0].keys() for row in rows)
    ):
        raise ValueError("incomplete seed design")
    result = {}
    for key in rows[0]:
        samples = np.array([row[key] for row in rows])
        if not np.all(np.isfinite(samples)):
            raise ValueError("invalid replicate")
        mean = float(np.mean(samples))
        sd = float(np.std(samples, ddof=1))
        se = float(sd / np.sqrt(TRIALS))
        result[key] = {
            "mean": mean,
            "sd": sd,
            "se": se,
            "interval95": [mean - CRITICAL * se, mean + CRITICAL * se],
        }
    return result


def paired(natural: list[dict[str, float]], permuted: list[dict[str, float]]) -> dict:
    """Across-child uncertainty of paired contrasts, never across individual pairs."""
    differences = []
    for a, b in zip(natural, permuted, strict=True):
        if a.keys() != b.keys():
            raise ValueError("unpaired measurements")
        differences.append({k: b[k] - a[k] for k in a})
    return _summaries(differences)


def _smc(base: t1._Support, scenarios: list[dict], truth: np.ndarray) -> dict:
    samples = {"natural": [], "permuted": []}
    errors = {"natural": [], "permuted": []}
    elapsed = {"natural": 0.0, "permuted": 0.0}
    discrepancy = []
    worst = 0.0
    unique = set()
    for child, order in design():
        unique.add(order)
        moved, back = reordered(base, scenarios, order)
        diff = float(np.max(np.abs(t1._normalize(moved.joint) - truth[:, back])))
        if not diff < t1._TOL:
            raise ArithmeticError("target changed under permutation")
        worst = max(worst, diff)
        for arm, law in (("natural", base), ("permuted", moved)):
            start = perf_counter()
            estimate, ess, ancestors = t1._particle_filter(
                law, np.random.default_rng(child)
            )
            elapsed[arm] += perf_counter() - start
            if arm == "permuted":
                restored = np.empty_like(estimate)
                restored[:, back] = estimate
                estimate = restored
            samples[arm].append(estimate)
            errors[arm].append(
                {
                    **_distance(base, estimate, truth),
                    "min_particle_ess": ess,
                    "surviving_ancestors": ancestors,
                }
            )
        change = _distance(base, samples["permuted"][-1], samples["natural"][-1])
        del change["mean_pair_probability"]
        discrepancy.append(change)
    result = {
        "paired_trials": TRIALS,
        "distinct_orders": len(unique),
        "particles_per_run": t1._PARTICLES,
        "particle_updates_per_arm": TRIALS * t1._PARTICLES * N,
        "resampling_stages_per_arm": TRIALS * (N - 1),
        "max_exact_permutation_error": worst,
        "paired_differences": paired(errors["natural"], errors["permuted"]),
        "within_seed_discrepancy": _summaries(discrepancy),
        "t1_first_four_natural": _distance(
            base, np.mean(samples["natural"][:4], axis=0), truth
        ),
    }
    for arm, draws in samples.items():
        result[arm] = {
            "runs": len(draws),
            "elapsed_seconds": elapsed[arm],
            "across_seeds": _summaries(errors[arm]),
            "mean_distribution": _distance(base, np.mean(draws, axis=0), truth),
        }
    return result


def _rust(
    method: str,
    base: t1._Support,
    scenarios: list[dict],
    selection: dict,
    truth: np.ndarray,
) -> dict:
    guides = RING if method == "guided_split" else []
    request = {
        "classes": [0, 1, 0, 1],
        "scenarios": scenarios,
        "selection": selection,
        "budget": budget(),
        "queries": PAIRS,
        "guides": guides,
        "method": method,
    }
    start = perf_counter()
    report = solve(request)
    elapsed = perf_counter() - start
    b = request["budget"]
    expected = b["chains"] * b["draws"]
    moves = (
        b["chains"] * (b["draws"] + b["burn"])
        if method in ("uniform_split", "guided_split")
        else 0
    )
    if (
        report["publishable"] is not False
        or report["origin"] != "unverified"
        or report["scenario_count"] != 2
        or any(
            len(report[k]) != expected
            for k in ("worlds", "log_weights", "masses", "scenarios")
        )
        or any(p != 1.0 / expected for p in report["masses"])
        or any(s not in (0, 1) for s in report["scenarios"])
        or report["proposed_splits"] + report["proposed_merges"] != moves
    ):
        raise ArithmeticError("sampler accounting")
    mass = t1._histogram(base, report["worlds"], report["scenarios"], report["masses"])
    conditional = np.array([report["probabilities"], report["complements"]])
    references = t1._events(base, truth.sum(axis=0))
    diag = t1._diagnostics(report, PAIRS)
    if conditional.shape != references.shape or diag["required"] != 3 + 2 + len(PAIRS):
        raise ArithmeticError("incomplete monitoring")
    for key in ("rank", "folded", "bulk", "tail", "mcse"):
        diag[key + "_missing"] = diag["required"] - diag[key + "_available"]
    return {
        **_distance(base, mass, truth),
        "conditional_max_error": float(np.max(np.abs(conditional - references))),
        "diagnostics": diag,
        "elapsed_seconds": elapsed,
        "retained": expected,
        "guides": len(guides),
        "work": report["work"],
        "reserved_bytes": report["bytes"],
        **{
            key: report[key]
            for key in (
                "proposed_merges",
                "proposed_splits",
                "accepted_merges",
                "accepted_splits",
            )
        },
    }


def _reference(request: dict, report: dict) -> tuple[t1._Support, np.ndarray, dict]:
    cases = report["reference"]
    prior = {"family": "mep-v1", "lambda_ppm": 1000000, "discount_ppm": 0}
    if (
        request["selection"]["prior"] != prior
        or request["projection"]["classes"] != [0, 1, 0, 1]
        or request["budget"] != budget()
        or list(map(tuple, request["queries"])) != PAIRS
        or report["origin"] != "set_trajectory_v1"
        or report["publishable"] is not False
        or report["abstain"] is not True
        or report["method"] != "exact"
        or len(cases) != 2
        or t1._validate(cases, PAIRS, SEED) != (N, 4)
    ):
        raise ValueError("unexpected T1 design")
    base = t1._support(cases, PAIRS, N)
    truth = t1._normalize(base.joint)
    tails = t1._events(base, truth.sum(axis=0))
    observed = np.array([report["probabilities"], report["complements"]])
    masses = np.asarray(report["masses"])
    if (
        not np.array_equal(report["worlds"], base.worlds)
        or masses.shape != (4140,)
        or observed.shape != tails.shape
    ):
        raise ArithmeticError("incorrect support")
    error = float(np.max(np.abs(masses - truth.sum(axis=0))))
    if not all(
        x < t1._TOL
        for x in [
            error,
            np.max(np.abs(tails - observed)),
            np.max(np.abs(observed.sum(axis=0) - 1)),
            abs(masses.sum() - 1),
        ]
    ):
        raise ArithmeticError("oracle mismatch")
    return (
        base,
        truth,
        {
            "partitions": len(masses),
            "joint_cells": int(truth.size),
            "max_partition_error": error,
            **t1._compare_pairs(observed, tails),
        },
    )


def comparison() -> dict:
    """Measure the frozen T1 fixture only. No caller-supplied comparator data."""
    start = perf_counter()
    from .test_truth import run
    from .truth_oracle import mixed_input

    if t1._PARTICLES != 1024 or t1._SWEEPS != 128:
        raise ValueError("reference budget drift")
    request = mixed_input()
    report = run(request)
    base, truth, exact = _reference(request, report)
    cases = report["reference"]
    exact["elapsed_seconds"] = perf_counter() - start
    vi_start = perf_counter()
    approximation, vi = t1._variational(base)
    vi["elapsed_seconds"] = perf_counter() - vi_start
    vi.update(_distance(base, approximation, truth))
    rust = {
        method: _rust(method, base, cases, request["selection"], truth)
        for method in KERNELS
    }
    smc = _smc(base, cases, truth)
    duration = perf_counter() - start
    if duration > 600:
        raise TimeoutError("T2 worker budget")
    return {
        "protocol": "T2",
        "eligible": False,
        "abstain": True,
        "publication": False,
        "seed": SEED,
        "rows": N,
        "query_count": len(PAIRS),
        "scenarios": 2,
        "trajectories": 4,
        "budget_per_rust_method": budget(),
        "rust_chain_count": len(rust) * budget()["chains"],
        "rust_retained_draws": sum(r["retained"] for r in rust.values()),
        "rust_total_sweeps": len(rust)
        * budget()["chains"]
        * (budget()["burn"] + budget()["draws"]),
        "exact": exact,
        "structured_vi": vi,
        "rust": rust,
        "smc": smc,
        "elapsed_seconds": duration,
    }


def line(result: dict) -> str:
    text = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if len(text.encode("utf-8")) + 1 > 256 * 1024:
        raise ValueError("T2 output budget")
    return text


if __name__ == "__main__":
    import sys
    import warnings

    sys.excepthook = lambda kind, *_: print(
        "private comparison withheld", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _m, kind, *args, **kwargs: print(
        "private comparison warning", kind.__name__, file=sys.stderr
    )
    print(line(comparison()))
