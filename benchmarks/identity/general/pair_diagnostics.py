"""Two-sided X3 trace screen. Never replace the original sampler gate."""

import numpy as np

from .posterior import trace
from .subset_study import interval

SIDES = ("link", "separate")
EXTREMA = {
    "rank": max,
    "folded": max,
    "bulk": min,
    "tail": min,
    "mcse": max,
    "gap": max,
}


def contrast(delta: np.ndarray, counts: np.ndarray) -> dict:
    """Summarize signed differences on the same resampled populations."""
    return interval(delta.tolist(), counts) | {
        "better": int((delta < -1e-14).sum()),
        "tie": int((np.abs(delta) <= 1e-14).sum()),
        "worse": int((delta > 1e-14).sum()),
    }


def _side(entries: list[dict], joint: list[bool], known: bool) -> dict:
    flags = [e.get("exceeds", False) for e in entries]
    return {
        "passed": sum(e["resolved"] for e in entries),
        "unresolved": sum(e["unresolved"] for e in entries),
        "gap_failures": sum(e["gap"] > 0.10 for e in entries),
        "defined": sum("mcse" in e for e in entries),
        "over_twice": sum(flags) if known else None,
        "passed_over_twice": sum(
            ok and high for ok, high in zip(joint, flags, strict=True)
        )
        if known
        else None,
        **{
            reason: sum(e["reason"] == reason for e in entries)
            for reason in ("constant", "threshold", "undefined")
        },
        **{
            name: op((e[name] for e in entries if name in e), default=None)
            for name, op in EXTREMA.items()
        },
    }


def screen(series: np.ndarray, truth: np.ndarray | None) -> dict:
    """Trace both tails on four chains without retaining row identifiers."""
    if (
        series.ndim != 3
        or series.shape[2] != 2
        or not 1 <= series.shape[1] <= 66
        or len(series) % 8
        or not 256 <= len(series) <= 4096
        or not np.all((series > 0) & (series <= 1))
        or np.max(np.abs(series.sum(axis=2) - 1)) >= 1e-10
    ):
        raise ValueError("invalid series")
    if truth is not None and (
        truth.shape != series.shape[1:]
        or not np.all((truth > 0) & (truth <= 1))
        or np.max(np.abs(truth.sum(axis=1) - 1)) >= 1e-10
    ):
        raise ValueError("invalid target")
    entries = {side: [] for side in SIDES}
    joint = []
    for index in range(series.shape[1]):
        for t, side in enumerate(SIDES):
            x = series[:, index, t].reshape(4, -1)
            metric = trace(x, 0.01 if index < 8 else 0.025)
            gap = float(np.ptp(x.mean(axis=1)))
            unresolved = bool(np.min(np.ptp(x.reshape(8, -1), axis=1)) <= 1e-10)
            resolved = bool(metric["valid"] and gap <= 0.10 and not unresolved)
            item = metric | {"gap": gap, "unresolved": unresolved, "resolved": resolved}
            if "mcse" in metric and truth is not None:
                item["exceeds"] = bool(
                    abs(x.mean() - truth[index, t]) > 2 * metric["mcse"]
                )
            entries[side].append(item)
        joint.append(all(group[-1]["resolved"] for group in entries.values()))
    return {
        "pairs": len(joint),
        "passed": sum(joint),
        "critical_passed": sum(joint[:8]),
        **{
            side: _side(group, joint, truth is not None)
            for side, group in entries.items()
        },
    }


def combine(records: list[dict]) -> dict:
    """Aggregate only counters and extrema. Undefined extrema remain absent."""
    result = {
        k: sum(r[k] for r in records) for k in ("pairs", "passed", "critical_passed")
    }
    for side in SIDES:
        items = {}
        for key in records[0][side]:
            values = [r[side][key] for r in records if r[side][key] is not None]
            items[key] = EXTREMA.get(key, sum)(values) if values else None
        result[side] = items
    return result
