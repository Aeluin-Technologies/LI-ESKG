"""Fixed-truth K4 recovery and exact expected losses on fresh two-report rosters."""

from itertools import product
from time import perf_counter

import numpy as np

from . import continuous_rates as cr
from .scale import limits, usage

TRUTHS = (*product((0.25, 0.75), repeat=2), (0.35, 0.65), (0.65, 0.35), (0.5, 0.5))
SIZES = (16, 128, 512)
N = 1000


def generate(index, truth):
    """Sample a new latent category per entity. Record only the pair of reports."""
    rng = np.random.default_rng([20261231, index])
    q = np.array([0.125, 0.375, 0.25, 0.25])
    coarse = (np.arange(4) // 2)[:, None] == (np.arange(4) // 2)
    mid = (coarse * q) / (coarse * q).sum(axis=1, keepdims=True)
    laws = []
    data = []
    for f in truth:
        kernel = f * np.eye(4) + (1 - f) * (mid + q) / 2
        latent = rng.choice(4, size=(N, max(SIZES)), p=q)
        cdf = kernel.cumsum(axis=1)
        cdf[:, -1] = 1.0
        reports = []
        for _ in range(2):
            u = rng.random((*latent.shape, 1))
            reports.append((u >= cdf[latent]).sum(axis=-1))
        data.append(reports[0] * 4 + reports[1])
        laws.append(kernel)
    return np.stack(data, axis=1), {
        (s, t): laws[s].T @ np.diag(q) @ laws[t] for s, t in cr.PAIRS
    }


def summarize(model, truth, values):
    """Score only after computing the posterior and both predictive tables."""
    target = np.array(truth)
    spec = bool(model.states) or all(v in (0.25, 0.75) for v in truth)
    if model.states:
        inside = (values >= 0.025).all(axis=2)
        delta = model.mean - target
        order = model.mean[:, 0] - model.mean[:, 1]
        centered = delta
    else:
        low, high = model.weights.transpose(2, 0, 1)
        total = low + high
        low, high = low / total, high / total
        cr.check_cutoff(low)
        cr.check_cutoff(high)
        inside = ((low >= 0.025) | (target == 0.75)) & (
            (low < 0.975) | (target == 0.25)
        )
        delta = np.where(
            low >= high, (0.25 - target) + 0.5 * high, (0.75 - target) - 0.5 * low
        )
        order = 0.5 * (high[:, 0] - high[:, 1])
        centered = 0.5 * np.where(high.mean(axis=0) < 0.5, high, -low)
    ties = int((abs(order) <= cr.TOL).sum())
    positive = int((order > cr.TOL).sum())
    negative = int((order < -cr.TOL).sum())
    coverage = inside.sum(axis=0)
    bias = delta.mean(axis=0)
    # The grid can be so concentrated that deviations need scaling before squaring.
    scale = np.max(abs(delta), axis=0)
    scaled = delta / np.where(scale > 0, scale, 1.0)
    spread = np.max(abs(centered), axis=0)
    normalized = centered / np.where(spread > 0, spread, 1.0)
    sd = np.where(
        np.ptp(centered, axis=0) > 0, normalized.std(axis=0, ddof=1) * spread, 0.0
    )
    std = [
        abs(float(b) / float(d)) if d > 0 else None
        for b, d in zip(bias, sd, strict=True)
    ]
    median = None if None in std else sum(std) / 2
    return {
        "specified": spec,
        "bias": bias.tolist(),
        "standardized": std,
        "median": median,
        "sample_sd": sd.tolist(),
        "rmse": (scale * np.sqrt((scaled**2).mean(axis=0))).tolist(),
        "posterior_sd": model.sd.mean(axis=0).tolist(),
        "covered": coverage.tolist(),
        "order": [positive, ties, negative],
        "screen": bool(
            spec
            and median is not None
            and median < 0.15
            and np.all((coverage >= 900) & (coverage <= 980))
        ),
    }


def losses(forecast, truth, audit):
    """Integrate over the independent future partition and both observed reports."""
    other = 2 * cr.BACKGROUND
    link = forecast / (forecast + other)
    separate = other / (forecast + other)
    audit.positive("outcomes", link, required=True)
    audit.positive("outcomes", separate, required=True)
    audit.verify("outcome_sum", link + separate, 1)
    brier = truth * separate**2 + other * link**2
    ll = -truth * np.log(link) - other * np.log(separate)
    return np.stack([x.sum(axis=(-2, -1)) / 3 for x in (brier, ll)], axis=-1)


def paired(grid, continuous, laws, audit):
    output = {}
    for pair, truth in laws.items():
        known = losses(truth, truth, audit)
        row = {"known": known.tolist()}
        risks = []
        for model, name in ((grid, "grid"), (continuous, "continuous")):
            forecast = model.predict(*pair)
            loss = losses(forecast, truth, audit)
            if not (loss.shape == (N, 2) and (loss >= known - cr.TOL).all()):
                raise ArithmeticError("regret")
            risks.append(loss)
            row[name] = {
                "loss": loss.mean(axis=0).tolist(),
                "tv": float(0.5 * abs(forecast - truth).sum(axis=(1, 2)).mean()),
                "margin": float(
                    max(abs(forecast.sum(axis=j) - cr.Q).max() for j in (1, 2))
                ),
            }
        diff = risks[1] - risks[0]
        row["delta"] = diff.mean(axis=0).tolist()
        row["se"] = (diff.std(axis=0, ddof=1) / np.sqrt(N)).tolist()
        output[str(pair[0]) + str(pair[1])] = row
    return output


def run():
    start = perf_counter()
    worker = limits()
    if not worker["verified"]:
        raise RuntimeError("unverified worker")
    audit = cr.Audit()
    rows = []
    for i, truth in enumerate(TRUTHS):
        data, laws = generate(i, truth)
        for m in SIZES:
            counts = np.zeros((N, 2, 16), dtype=int)
            np.add.at(
                counts,
                (
                    np.arange(N)[:, None, None],
                    np.arange(2)[None, :, None],
                    data[:, :, :m],
                ),
                1,
            )
            tables = counts.reshape(N, 2, 4, 4)
            grid, continuous = cr.fit(tables, audit)
            comparison = paired(grid, continuous, laws, audit)
            _, p = cr.tails(tables, truth, continuous, audit)
            rows.append(
                {
                    "truth": truth,
                    "m": m,
                    "forecast": comparison,
                    "grid": summarize(grid, truth, None),
                    "continuous": summarize(continuous, truth, p),
                }
            )
    if len(rows) != 21:
        raise ArithmeticError("incomplete")
    return {
        "rows": rows,
        "replicates": N,
        "worker": worker,
        "errors": audit.errors,
        "underflow": audit.underflow,
        "seconds": perf_counter() - start,
        "usage": usage(),
    }


if __name__ == "__main__":
    cr.output(run)
