"""Private K3 sensitivity analysis. No prediction labels or decision route."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logsumexp

from .nested_model import PRIORS, Design, combine, source_design

CELLS = tuple(PRIORS["hierarchical"])
PRIOR = np.asarray(list(PRIORS["hierarchical"].values()))
FUNCTIONS = np.array([[1, 1, 0], [1, 3, -2], [3, 1, 2], [3, 3, 0]], dtype=float) / 4
CLASSES = {
    "none": (0, 0, 0, 0),
    "source_0": (0, 0, 1, 1),
    "source_1": (0, 1, 0, 1),
    "unordered": (0, 1, 1, 2),
    "ordered": (0, 1, 2, 3),
}
TOL = 1e-10


def groups(resolution: str) -> list[list[int]]:
    codes = CLASSES[resolution]
    return [[i for i, v in enumerate(codes) if v == key] for key in sorted(set(codes))]


def vertices(resolution: str):
    """Select exactly one representative per training equivalence class."""
    blocks = groups(resolution)
    masses = [PRIOR[g].sum() for g in blocks]
    for selected in product(*blocks):
        prior = np.zeros(4)
        prior[list(selected)] = masses
        yield prior


def check_equivalence(design: list[str], t: np.ndarray, u: np.ndarray) -> float:
    """Equal distributions must yield equal likelihoods in each stage."""
    error = max(
        float(np.ptp(x[g]))
        for kind, x in zip(design, (t, u, t + u), strict=True)
        for g in groups(kind)
    )
    if not error < TOL:
        raise ArithmeticError("broken grid symmetry")
    return error


@dataclass(frozen=True, repr=False)
class Mixture:
    logs: np.ndarray
    means: np.ndarray
    tails: np.ndarray
    dropped: tuple[int, int, int]


def mixture(prior, log_evidence, tails) -> Mixture:
    """Omit zero-prior cells exactly and compute each opposing tail directly."""
    positive = prior > 0
    z = log_evidence[positive] + np.log(prior[positive])
    logs = z - logsumexp(z)
    w = np.exp(logs)
    if not np.isfinite(logs).all() or not abs(w.sum() - 1) < TOL:
        raise ArithmeticError("posterior normalization")
    terms = tails[positive] + logs[:, None, None]
    weights = np.exp(terms - terms.max(axis=0))
    p = np.exp(logsumexp(terms, axis=0))
    normal = p.sum(axis=1)
    if not np.all(p > 0) or not np.all(abs(normal - 1) < TOL):
        raise ArithmeticError("invalid mixture")
    rates = FUNCTIONS[positive]
    lost = (
        int(np.count_nonzero(w == 0)),
        int(
            np.count_nonzero(
                (w[:, None] > 0) & (rates != 0) & (w[:, None] * rates == 0)
            )
        ),
        int(np.count_nonzero(weights == 0)),
    )
    return Mixture(logs, w @ rates, p / normal[:, None], lost)


@dataclass(frozen=True, repr=False)
class Envelope:
    """Only pooled widths and parameter intervals may enter the study report."""

    baseline: Mixture
    lower: np.ndarray
    upper: np.ndarray
    audit: dict


def envelope(resolution, log_evidence, tails) -> Envelope:
    base = mixture(PRIOR, log_evidence, tails)
    low = np.full_like(base.tails, np.inf)
    high = np.full_like(base.tails, -np.inf)
    means = []
    dropped = np.array(base.dropped)
    for vertex in vertices(resolution):
        x = mixture(vertex, log_evidence, tails)
        means.append(x.means)
        np.minimum(low, x.tails, out=low)
        np.maximum(high, x.tails, out=high)
        dropped += x.dropped
    bounds = np.array([np.min(means, axis=0), np.max(means, axis=0)])
    for a, b, v in ((low, high, base.tails), (*bounds, base.means)):
        if not np.all((a <= v + TOL) & (v <= b + TOL)):
            raise ArithmeticError("posterior outside prior envelope")
    widths = high - low
    if not np.all(abs(widths[:, 0] - widths[:, 1]) < TOL):
        raise ArithmeticError("opposing widths")
    summary = {
        "mean": base.means.tolist(),
        "bounds": bounds.tolist(),
        "logs": base.logs.tolist(),
        "vertices": len(means),
        "dropped": dropped.tolist(),
        "max_width": float(widths[:, 0].max()),
        "mean_width": float(widths[:, 0].mean()),
    }
    return Envelope(base, low, high, summary)


def evaluate(d: Design, queries: list[tuple[int, int]]):
    """Freeze paired estimates and bounds before using any U membership."""
    parts = {k: d.solve(k, inspect_rates=True) for k in CELLS}
    resolution = source_design(d.labels, d.train_sources, d.sources)
    if any(v.audit["resolution"] != resolution for v in parts.values()):
        raise ValueError("unverified structural design")
    t, u = (
        np.array([v.audit[k] for v in parts.values()])
        for k in ("training", "prediction")
    )
    error = check_equivalence(resolution, t, u)
    control = combine(parts, "hierarchical")
    tails = np.log(
        np.asarray([v.pairs(queries) for v in parts.values()]).transpose(0, 2, 1)
    )
    cut = envelope(resolution[0], t, tails)
    joint = envelope(resolution[0], t + u, tails)
    p, q = control.pairs(queries)
    if not np.all(
        abs(np.log(joint.baseline.tails) - np.log(np.column_stack((p, q)))) < TOL
    ):
        raise ArithmeticError("inconsistent K2 control")
    a, b = cut.baseline, joint.baseline
    logs = [float(x[2] - x[1]) for x in (t, u, t + u)]
    if (
        not max(
            abs(logs[i] - float(x.logs[2] - x.logs[1])) for i, x in [(0, a), (2, b)]
        )
        < TOL
    ):
        raise ArithmeticError("grid odds")
    details = {
        "resolution": resolution,
        "error": error,
        "log_odds": logs,
        "cut": cut.audit,
        "joint": joint.audit,
        "tv": float(np.abs(np.exp(a.logs) - np.exp(b.logs)).sum() / 2),
        "change": float(np.abs(a.tails[:, 0] - p).max()),
        "native": {
            k: {
                j: v.audit[j]
                for j in ("work", "bytes", "training", "prediction", "dropped")
            }
            for k, v in parts.items()
        },
    }
    return cut, joint, (p, q), details
