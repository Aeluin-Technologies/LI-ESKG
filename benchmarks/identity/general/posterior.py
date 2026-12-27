"""Scientific diagnostics and losses for unprivileged research projections."""

from __future__ import annotations

import json
from collections.abc import Sequence

import arviz as az
import licorne
import numpy as np
from numpy.typing import NDArray

type Pairs = Sequence[Sequence[int]]
type Vector = NDArray[np.float64]


def trace(values: NDArray, limit: float | None = None) -> dict:
    """Check all required components before accepting library diagnostics."""
    result = {"valid": False, "reason": "invalid_shape"}
    if values.ndim != 2 or not (
        4 <= values.shape[0] <= 8 and 64 <= values.shape[1] <= 1024
    ):
        return result
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all():
        return result
    # ArviZ split diagnostics discard the central draw of odd chains.
    half = x.shape[1] // 2
    halves = np.concatenate((x[:, :half], x[:, -half:]), axis=0)
    low, high = np.quantile(x, [0.05, 0.95], method="linear")
    components = {
        "raw": x,
        "split": halves,
        "folded": np.abs(halves - np.median(halves)),
        "low": x <= low,
        "high": x <= high,
        "split_low": halves <= low,
        "split_high": halves <= high,
    }
    bad = [k for k, a in components.items() if np.any(np.all(a == a[:, :1], axis=1))]
    # Report estimable components even when a different component vetoes
    # qualification. In particular a binary trace can have a meaningful
    # mean MCSE while the upper quantile indicator is identically true.
    if "raw" in bad or "split" in bad:
        return {"valid": False, "reason": "constant", "components": bad}
    stats = {
        "rank": float(az.rhat(x, method="z_scale")),
        "bulk": float(az.ess(x, method="bulk")),
        "mcse": float(az.mcse(x, method="mean")),
    }
    if "folded" not in bad:
        stats["folded"] = float(az.rhat(x, method="folded"))
    if not {"low", "high", "split_low", "split_high"}.intersection(bad):
        stats["tail"] = float(az.ess(x, method="tail", prob=(0.05, 0.95)))
    if not all(np.isfinite(v) and v > 0 for v in stats.values()):
        return {"valid": False, "reason": "undefined"}
    if bad:
        return {**stats, "valid": False, "reason": "constant", "components": bad}
    valid = (
        max(stats["rank"], stats["folded"]) < 1.01
        and min(stats["bulk"], stats["tail"]) >= 400
        and (limit is None or stats["mcse"] <= limit)
    )
    return {**stats, "valid": bool(valid), "reason": None if valid else "threshold"}


def _worlds(report: dict) -> NDArray[np.int32]:
    worlds = report["worlds"]
    if (
        not 1 <= len(worlds) <= 8192
        or not 2 <= len(worlds[0]) <= 4096
        or any(len(w) != len(worlds[0]) for w in worlds)
    ):
        raise ValueError("world budget")
    labels = np.asarray(worlds)
    if (
        labels.ndim != 2
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() >= labels.shape[1]
    ):
        raise ValueError("world labels")
    return labels.astype(np.int32, copy=False)


def _pairs(queries: Pairs, n: int) -> NDArray[np.int32]:
    if not 1 <= len(queries) <= min(524288, n * (n - 1) // 2):
        raise ValueError("query budget")
    pairs = np.asarray(queries)
    if (
        pairs.shape != (len(queries), 2)
        or pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or pairs.max() >= n
        or np.any(pairs[:, 0] >= pairs[:, 1])
    ):
        raise ValueError("query references")
    keys = pairs[:, 0].astype(np.int64) * n + pairs[:, 1]
    if np.any(keys[1:] <= keys[:-1]):
        raise ValueError("query order")
    return pairs.astype(np.int32, copy=False)


def tails(report: dict, queries: Pairs) -> tuple[Vector, Vector]:
    """Score weighted worlds in bounded chunks. A sampled zero remains zero."""
    worlds = _worlds(report)
    pairs = _pairs(queries, worlds.shape[1])
    d = len(worlds)
    weights = np.asarray(report["masses"], dtype=float)
    if (
        weights.shape != (d,)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or abs(weights.sum() - 1.0) >= 1e-10
    ):
        raise ValueError("world masses")
    sampled = bool(report["scenarios"])
    if sampled and (
        len(report["scenarios"]) != d or np.any(np.abs(weights - 1.0 / d) > 1e-14)
    ):
        raise ValueError("empirical weights")
    p = np.empty(len(pairs))
    q = np.empty_like(p)
    for start in range(0, len(pairs), 256):
        block = pairs[start : start + 256]
        agree = worlds[:, block[:, 0]] == worlds[:, block[:, 1]]
        if sampled:
            yes = agree.sum(axis=0, dtype=np.int64)
            no = (~agree).sum(axis=0, dtype=np.int64)
        else:
            yes = np.einsum("i,ij->j", weights, agree)
            no = np.einsum("i,ij->j", weights, ~agree)
        total = yes + no
        p[start : start + len(block)] = yes / total
        q[start : start + len(block)] = no / total
    return p, q


def diagnose(
    report: dict,
    queries: Pairs,
    chains: int,
    critical: Sequence[int],
    exploratory: Sequence[int],
) -> dict:
    """Check frozen query indices, all required scalars and both chain ranges."""
    failed = {"status": "indeterminate", "publication": False, "reason": "incomplete"}
    if not 4 <= chains <= 8 or not 1 <= len(critical) + len(exploratory) <= 256:
        return failed
    indices = (*critical, *exploratory)
    if len(set(indices)) != len(indices) or any(
        type(i) is not int or i < 0 or i >= len(queries) for i in indices
    ):
        return failed
    try:
        labels = _worlds(report)
        pairs = _pairs(queries, labels.shape[1])
        d = len(labels)
        logs = np.asarray(report["log_weights"], dtype=float)
        scenarios = np.asarray(report["scenarios"])
        count = report["scenario_count"]
        masses = np.asarray(report["masses"], dtype=float)
        gap = float(report["max_gap"])
        if (
            d % chains
            or not 64 <= d // chains <= 1024
            or masses.shape != (d,)
            or not np.isfinite(masses).all()
            or np.any(np.abs(masses - 1.0 / d) > 1e-14)
            or logs.shape != (d,)
            or scenarios.shape != (d,)
            or scenarios.dtype.kind not in "iu"
            or not 1 <= count <= 4
            or scenarios.min() < 0
            or scenarios.max() >= count
            or not 0 <= gap <= 1
        ):
            return failed
        cond = [
            np.asarray(report[k], dtype=float) for k in ("probabilities", "complements")
        ]
        if any(
            a.shape != (len(pairs),) or not np.isfinite(a).all() or np.any(a <= 0)
            for a in cond
        ) or np.any(np.abs(cond[0] + cond[1] - 1) > 1e-10):
            return failed
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return failed
    raw = {
        "blocks": labels.max(axis=1) + 1,
        "largest": np.asarray([np.bincount(w).max() for w in labels]),
        "target": logs,
    }
    if count > 1:
        raw.update({f"scenario_{t}": scenarios == t for t in range(count)})
    metrics = {name: trace(v.reshape(chains, -1)) for name, v in raw.items()}
    max_gap = 0.0
    for index in indices:
        i, j = pairs[index]
        a = (labels[:, i] == labels[:, j]).reshape(chains, -1)
        empirical = float(np.ptp(a.mean(axis=1)))
        max_gap = max(max_gap, empirical)
        limit = 0.01 if index in critical else 0.025
        metrics[f"pair_{index}"] = {**trace(a, limit), "gap": empirical, "limit": limit}
    passed = all(d["valid"] for d in metrics.values()) and max(gap, max_gap) <= 0.10
    return {
        "status": "passed" if passed else "indeterminate",
        "publication": False,
        "conditional_gap": gap,
        "empirical_gap": max_gap,
        "metrics": metrics,
        "unmonitored": len(queries) - len(indices),
    }


def decide(
    report: dict, status: str, merge_cost: float, split_cost: float
) -> list[dict]:
    """Compare bounded Rust actions, preserving all abstentions and ties."""
    labels = _worlds(report)
    if labels.shape[1] > 864 or labels.size > 4_000_000:
        raise ValueError("decision budget")
    exact = not report["scenarios"]
    request = {
        "labels": [row.tobytes().hex() for row in labels.astype(">u2")],
        "scores": report["log_weights"],
        "masses": report["masses"],
        "exact": exact,
        "merge_cost": merge_cost,
        "split_cost": split_cost,
    }
    response = json.loads(
        licorne.general_decide(
            json.dumps(request, separators=(",", ":"), allow_nan=False)
        )
    )
    for result in response:
        result["search"] = (
            "exhaustive"
            if exact
            else ("visited" if result["name"] == "MAP" else "restricted")
        )
        result["unique_preference"] = result["ties"] == 1
        result["diagnostic_status"] = status
        # A diagnostic label can never prove a 95% independent risk bound.
        result["abstain"] = True
    response.append(
        {
            "name": "abstain",
            "labels": None,
            "risk": None,
            "abstain": True,
            "ties": 0,
            "publication": False,
            "search": "none",
        }
    )
    return response
