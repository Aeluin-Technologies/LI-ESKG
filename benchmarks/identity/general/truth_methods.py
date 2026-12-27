"""Shared-scenario scientific comparisons on small synthetic set-history tables."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import gammaln, logsumexp

from .methods import solve
from .posterior import diagnose

_CHAINS = 4
_DRAWS = 1024
_PARTICLES = 1024
_REPEATS = 4
_SWEEPS = 128
_TOL = 1e-10


@dataclass(frozen=True)
class _Support:
    n: int
    weights: np.ndarray
    blocks: np.ndarray
    offset: float
    worlds: np.ndarray
    indices: dict[tuple[int, ...], int]
    shared: np.ndarray
    joint: np.ndarray


def _simplex(values: list[float]) -> bool:
    return (
        all(type(x) in (float, int) and 0 < x <= 1 for x in values)
        and abs(math.fsum(values) - 1) <= 1e-12
    )


def _validate(
    cases: list[dict], pairs: list[tuple[int, int]], seed: int
) -> tuple[int, int]:
    if not (
        type(seed) is int
        and 0 <= seed < 2**64
        and type(cases) is list
        and 1 <= len(cases) <= 4
    ):
        raise ValueError("invalid experiment")
    n = h = 0
    for case in cases:
        if (
            type(case) is not dict
            or len(case) != 3
            or set(case) != {"weight", "prior", "log_mass"}
        ):
            raise ValueError("invalid scenario")
        prior = case["prior"]
        rows = case["log_mass"]
        if not (
            type(prior) is list
            and 3 <= len(prior) <= 64
            and type(rows) is list
            and 2 <= len(rows) <= 8
            and (not n or (n, h) == (len(rows), len(prior)))
            and _simplex(prior)
        ):
            raise ValueError("unsupported experiment shape")
        n, h = len(rows), len(prior)
        if any(
            type(row) is not list
            or len(row) != h
            or any(type(x) not in (int, float) or not -1e9 <= x <= 0 for x in row)
            for row in rows
        ):
            raise ValueError("invalid emission")
    if not _simplex([s["weight"] for s in cases]):
        raise ValueError("invalid scenario weights")
    if not (
        type(pairs) is list
        and 1 <= len(pairs) <= n * (n - 1) // 2
        and all(
            type(pair) is tuple
            and len(pair) == 2
            and all(type(i) is int for i in pair)
            and 0 <= pair[0] < pair[1] < n
            for pair in pairs
        )
        and pairs == sorted(set(pairs))
    ):
        raise ValueError("invalid query support")
    return n, h


def _normalize(logs: np.ndarray) -> np.ndarray:
    p = np.exp(logs - logsumexp(logs))
    if not np.all(p >= np.finfo(float).tiny) or not abs(p.sum() - 1) < _TOL:
        raise ArithmeticError("unrepresentable categorical distribution")
    return p / p.sum()


def _support(cases: list[dict], pairs: list[tuple[int, int]], n: int) -> _Support:
    # Each nonempty subset has a single scenario-conditioned block integral.
    weights = np.array([s["weight"] for s in cases], dtype=float)
    priors = np.array([s["prior"] for s in cases], dtype=float)
    emissions = np.array([s["log_mass"] for s in cases], dtype=float)
    centers = emissions.max(axis=(0, 2))
    powers = 1 << np.arange(n)
    subsets = (np.arange(1 << n)[:, None] & powers) != 0
    blocks = logsumexp(
        np.log(priors)[:, None, :] + subsets @ (emissions - centers[None, :, None]),
        axis=2,
    )
    blocks[:, 0] = 0.0
    # Enumerate independently of Rust. Restricted growth assigns the
    # next observation to any occupied block or to one new block.
    labels = [(0,)]
    for _ in range(1, n):
        labels = [(*w, s) for w in labels for s in range(max(w) + 2)]
    worlds = np.asarray(labels)
    masks = np.stack([((worlds == k) * powers).sum(axis=1) for k in range(n)], axis=1)
    sizes = np.bitwise_count(masks).astype(float)
    cohort = np.where(sizes > 0, math.log(n) + gammaln(np.maximum(sizes, 1)), 0.0)
    log_prior = cohort.sum(axis=1) + gammaln(float(n)) - gammaln(2.0 * n)
    if not abs(logsumexp(log_prior)) < _TOL:
        raise ArithmeticError("partition normalization")
    joint = np.log(weights)[:, None] + log_prior + blocks[:, masks].sum(axis=2)
    i, j = np.array(pairs).T
    return _Support(
        n,
        weights,
        blocks,
        math.fsum(centers),
        worlds,
        {w: k for k, w in enumerate(labels)},
        worlds[:, i] == worlds[:, j],
        joint,
    )


def _events(law: _Support, mass: np.ndarray) -> np.ndarray:
    values = np.stack([mass @ law.shared, mass @ (~law.shared)])
    if not np.all(np.abs(values.sum(axis=0) - 1) < _TOL):
        raise ArithmeticError("invalid event total")
    return values


def _compare_pairs(values: np.ndarray, expected: np.ndarray) -> dict:
    errors = np.abs(values - expected)
    return {
        "mean_pair_probability": float(values[0].mean()),
        "mean_pair_error": float(errors[0].mean()),
        "max_pair_error": float(errors[0].max()),
        "max_complement_error": float(errors[1].max()),
    }


def _errors(law: _Support, estimate: np.ndarray, truth: np.ndarray) -> dict:
    return {
        **_compare_pairs(
            _events(law, estimate.sum(axis=0)), _events(law, truth.sum(axis=0))
        ),
        "max_scenario_error": float(
            np.abs(estimate.sum(axis=1) - truth.sum(axis=1)).max()
        ),
        "joint_tv": float(0.5 * np.abs(estimate - truth).sum()),
    }


def _variational(law: _Support) -> tuple[np.ndarray, dict]:
    # The only factorization is between global scenario and partition.
    scenario = law.weights.copy()
    previous = -math.inf
    for iteration in range(1, _SWEEPS + 1):
        partition = _normalize(scenario @ law.joint)
        updated = _normalize(law.joint @ partition)
        joint = updated[:, None] * partition
        if not np.all(joint >= np.finfo(float).tiny):
            raise ArithmeticError("unrepresentable product law")
        elbo = float(np.sum(joint * (law.joint - np.log(joint))))
        if elbo + _TOL < previous:
            raise ArithmeticError("coordinate objective decreased")
        residual = float(np.max(np.abs(updated - scenario)))
        if residual <= 1e-12:
            break
        scenario = updated
        previous = elbo
    gap = float(logsumexp(law.joint) - elbo)
    if gap < -_TOL:
        raise ArithmeticError("inconsistent evidence")
    return joint, {
        "iterations": iteration,
        "coordinate_residual": residual,
        "stationary": residual <= 1e-12,
        "elbo_gap": max(0.0, gap),
        "log_elbo": elbo + law.offset,
        "joint_cell_visits": int(3 * iteration * joint.size),
    }


def _histogram(law: _Support, worlds, scenarios, weights) -> np.ndarray:
    mass = np.zeros_like(law.joint)
    keys = [law.indices[tuple(w)] for w in worlds]
    np.add.at(mass, (scenarios, keys), weights)
    return mass


def _particle_filter(
    law: _Support, rng: np.random.Generator
) -> tuple[np.ndarray, float, int]:
    count = _PARTICLES
    particle = np.arange(count)
    root = particle
    regimes = rng.choice(len(law.weights), size=count, p=law.weights)
    worlds = np.zeros((count, law.n), dtype=np.int64)
    groups = np.zeros_like(worlds)
    occupied = np.zeros(count, dtype=np.int64)
    min_ess = float(count)
    for i in range(law.n):
        # The n birth tickets and i existing-row tickets draw the exact
        # prior predictive at fixed final theta. Only evidence remains
        # in the importance ratio. No future report enters this update.
        tickets = rng.integers(law.n + i, size=count)
        birth = tickets >= i
        slots = np.where(birth, occupied, worlds[particle, np.minimum(tickets, i)])
        worlds[:, i] = slots
        occupied += birth
        old = groups[particle, slots]
        new = old | (1 << i)
        groups[particle, slots] = new
        probabilities = _normalize(law.blocks[regimes, new] - law.blocks[regimes, old])
        min_ess = min(min_ess, float(1 / (probabilities @ probabilities)))
        if i + 1 < law.n:
            parents = rng.choice(count, size=count, p=probabilities)
            regimes, root = regimes[parents], root[parents]
            worlds, groups, occupied = (
                worlds[parents],
                groups[parents],
                occupied[parents],
            )
    return (
        _histogram(law, worlds, regimes, probabilities),
        min_ess,
        len(np.unique(root)),
    )


def _smc(law: _Support, seed: int, truth: np.ndarray) -> dict:
    runs = []
    diagnostics = []
    for stream in np.random.SeedSequence(seed).spawn(_REPEATS):
        mass, ess, ancestors = _particle_filter(law, np.random.default_rng(stream))
        runs.append(mass)
        diagnostics.append(
            {
                **_errors(law, mass, truth),
                "min_particle_ess": ess,
                "surviving_ancestors": ancestors,
            }
        )
    return {
        **_errors(law, np.mean(runs, axis=0), truth),
        "repetitions": _REPEATS,
        "particles": _PARTICLES,
        "resampling_steps": law.n - 1,
        "particle_updates": _REPEATS * _PARTICLES * law.n,
        "runs": diagnostics,
    }


def _diagnostics(report: dict, pairs: list[tuple[int, int]]) -> dict:
    assessment = diagnose(report, pairs, _CHAINS, list(range(len(pairs))), [])
    metrics = assessment.get("metrics", {})
    result = {
        "status": assessment["status"],
        "required": len(metrics),
        "failed": sum(not value["valid"] for value in metrics.values()),
        "conditional_gap": report["max_gap"],
    }
    if "empirical_gap" in assessment:
        result["empirical_gap"] = assessment["empirical_gap"]
    for field in ("rank", "folded", "bulk", "tail", "mcse"):
        values = [entry[field] for entry in metrics.values() if field in entry]
        result[field + "_available"] = len(values)
        if values:
            result[field + ("_min" if field in ("bulk", "tail") else "_max")] = (
                min if field in ("bulk", "tail") else max
            )(values)
    return result


def compare(scenarios: list[dict], queries: list[tuple[int, int]], seed: int) -> dict:
    """Compare bounded methods on the same authorized synthetic law, returning only aggregates."""
    n, h = _validate(scenarios, queries, seed)
    start = perf_counter()
    law = _support(scenarios, queries, n)
    truth = _normalize(law.joint)
    expected = _events(law, truth.sum(axis=0))
    methods = {
        "exact": {
            "partitions": len(law.worlds),
            "joint_cells": int(truth.size),
            "log_evidence": float(logsumexp(law.joint) + law.offset),
            "mean_pair_probability": float(expected[0].mean()),
            "elapsed_seconds": perf_counter() - start,
        }
    }
    start = perf_counter()
    estimate, stats = _variational(law)
    methods["structured_vi"] = {
        **_errors(law, estimate, truth),
        **stats,
        "elapsed_seconds": perf_counter() - start,
    }
    start = perf_counter()
    stats = _smc(law, seed, truth)
    methods["smc"] = {**stats, "elapsed_seconds": perf_counter() - start}
    budget = {
        "chains": _CHAINS,
        "draws": _DRAWS,
        "burn": 512,
        "seed": seed,
        "work": 100_000_000_000,
        "bytes": 536870912,
    }
    common = {
        "classes": [i % 2 for i in range(h)],
        "scenarios": scenarios,
        "selection": {
            "profile": "custom_partition_model",
            "prior": {"family": "mep-v1", "lambda_ppm": 1000000, "discount_ppm": 0},
        },
        "budget": budget,
        "queries": queries,
        "guides": [],
    }
    for method in ("exact", "collapsed", "partial", "uniform_split"):
        start = perf_counter()
        run = solve(common | {"method": method})
        elapsed = perf_counter() - start
        if run["publishable"] or run["origin"] != "unverified":
            raise ValueError("invalid research origin")
        cost = {
            "elapsed_seconds": elapsed,
            "work": run["work"],
            "reserved_bytes": run["bytes"],
        }
        conditional = np.asarray([run["probabilities"], run["complements"]])
        if method == "exact":
            if not np.array_equal(run["worlds"], law.worlds):
                raise ArithmeticError("support mismatch")
            error = float(np.max(np.abs(run["masses"] - truth.sum(axis=0))))
            if not max(error, float(np.max(np.abs(conditional - expected)))) < _TOL:
                raise ArithmeticError("reference mismatch")
            methods["rust_exact"] = {
                **_compare_pairs(conditional, expected),
                **cost,
                "max_partition_error": error,
            }
            continue
        mass = _histogram(law, run["worlds"], run["scenarios"], run["masses"])
        methods[method] = {
            **_errors(law, mass, truth),
            **cost,
            "conditional_max_error": float(np.max(np.abs(conditional - expected))),
            "diagnostics": _diagnostics(run, queries),
        }
        if method == "uniform_split":
            for key in (
                "proposed_merges",
                "proposed_splits",
                "accepted_merges",
                "accepted_splits",
            ):
                methods[method][key] = run[key]
    result = {
        "n": n,
        "trajectories": h,
        "scenario_count": len(scenarios),
        "query_count": len(queries),
        "theta": n,
        "seed": seed,
        "budget": budget,
        "publication": False,
        "abstain": True,
        "methods": methods,
    }
    json.dumps(result, allow_nan=False)
    return result
