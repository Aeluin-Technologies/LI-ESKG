"""Known categorical Q. Verified pairs identify unordered or ordered source rates."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from .nested_model import Design
from .resolution_oracle import BASE, CELLS, RATES, kernel, output, validate
from .scale import limits, usage

PARENTS = (0, 0, 1, 1)
COUNTS = (1, 4, 16, 64, 128)
DRAWS = 1000


def generate(rng, q, emission, source_pairs):
    """Independent latent draw per entity. Separate measurement noise for both rows."""
    data = []
    for pair in source_pairs:
        latent = rng.choice(len(q), size=(DRAWS, max(COUNTS)), p=q)
        reports = []
        for s in pair:
            cdf = emission[s].cumsum(axis=1)
            u = rng.random((*latent.shape, 1))
            reports.append((u >= cdf[latent]).sum(axis=2))
        data.append(np.stack(reports, axis=-1))
    return np.stack(data, axis=1)


def contributions(reports, q, channel, source_pairs):
    """Marginalize the common key once per verified pair, dividing by Q⊗Q."""
    columns = []
    for index, (s, t) in enumerate(source_pairs):
        absolute = np.einsum("h,chi,chj->cij", q, channel[:, s], channel[:, t])
        odds = absolute / np.outer(q, q)
        i, j = reports[:, index].transpose(2, 0, 1)
        columns.append(np.log(odds[:, i, j]).transpose(1, 2, 0))
    return np.stack(columns, axis=1)


def verify(q, pairs, first, expected, errors):
    """Compare only T. The fixed dummy U is separate and never enters recovery."""
    m = first.shape[1]
    fine = {}

    def index(i):
        return fine.setdefault(i, len(fine))

    t = [index(i) for i in first.ravel().tolist()]
    u = [index(i) for i in (0, 1)]
    parent = {}
    mapping = [parent.setdefault(PARENTS[i], len(parent)) for i in fine]
    d = Design(
        t,
        [i // 2 for i in range(len(t))],
        [s for pair in pairs for _ in range(m) for s in pair],
        u,
        [0, 1],
        mapping,
        [float(q[i]) for i in fine],
        [0.5] * len(parent),
    )
    status = "unordered" if pairs[0] == (0, 1) else "ordered"
    values = []
    for k in CELLS:
        fit = d.solve(k, inspect_rates=True)
        if fit.audit["resolution"][0] != status:
            raise ValueError("incorrect recovery design")
        values.append(fit.audit["training"])
    validate(errors, "training", values, expected)


def metrics(scores, truth, cross):
    lp = scores + np.log(BASE)
    weights = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    if (
        weights.shape != (DRAWS, 4)
        or not np.all(weights > 0)
        or not np.all(abs(weights.sum(axis=1) - 1) < 1e-10)
    ):
        raise ArithmeticError("grid mass")
    low = weights @ (RATES == 0.25)
    high = weights @ (RATES == 0.75)
    # Estimate errors from the opposite mass to avoid subtraction at a boundary.
    deltas = np.where(RATES[truth] == 0.25, high, -low) / 2
    bias = deltas.mean(axis=0)
    sd = np.where(np.ptp(deltas, axis=0) == 0.0, 0.0, deltas.std(axis=0, ddof=1))
    standardized = [
        abs(float(b) / float(s)) if s > 0 else None
        for b, s in zip(bias, sd, strict=True)
    ]
    median = None if None in standardized else sum(standardized) / 2
    coverage = np.where(RATES[truth] == 0.25, low >= 0.025, low < 0.975).mean(axis=0)
    difference = (high[:, 0] - high[:, 1]) / 2
    ties = int((abs(difference) <= 1e-10).sum())
    if cross and (ties != DRAWS or (weights[:, 1:3] > 0.5 + 1e-10).any()):
        raise ArithmeticError("spurious ordering")
    sign = np.sign(RATES[truth, 0] - RATES[truth, 1])
    correct = int((sign * difference > 1e-10).sum()) if sign else None
    return {
        "draws": DRAWS,
        "coverage": coverage.tolist(),
        "bias": bias.tolist(),
        "rmse": np.sqrt((deltas**2).mean(axis=0)).tolist(),
        "average_sd": (np.sqrt(low * high) / 2).mean(axis=0).tolist(),
        "empirical_sd": sd.tolist(),
        "standardized": standardized,
        "median": median,
        "mass": float(weights[:, truth].mean()),
        "correct": correct,
        "ties": ties,
        "screen": bool(
            not cross
            and median is not None
            and median < 0.15
            and np.all((coverage >= 0.90) & (coverage <= 0.98))
        ),
    }


def run():
    start = perf_counter()
    q, law = kernel(PARENTS)
    rows = []
    errors = {}
    for truth, cell in enumerate(CELLS):
        for k, pairs in enumerate((((0, 1), (0, 1)), ((0, 0), (1, 1)))):
            rng = np.random.default_rng([20261230, truth, k])
            reports = generate(rng, q, law[truth], pairs)
            scores = contributions(reports, q, law, pairs)
            for m in COUNTS:
                s = scores[:, :, :m].sum(axis=(1, 2))
                verify(q, pairs, reports[0, :, :m], s[0], errors)
                rows.append(
                    {"truth": cell, "design": "cross" if k == 0 else "repeated", "m": m}
                    | metrics(s, truth, k == 0)
                )
    return {
        "protocol": "K3",
        "worker": limits(),
        "seconds": perf_counter() - start,
        "usage": usage(),
        "rows": rows,
        "errors": errors,
        "eligible": False,
        "abstain": True,
        "publication": False,
    }


if __name__ == "__main__":
    output(run)
