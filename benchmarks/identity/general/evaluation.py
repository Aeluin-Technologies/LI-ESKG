"""Research metrics for frozen, finite universes. No publication authority."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.optimize import root
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.special import expit
from sklearn.metrics import average_precision_score

EDGES = (0, 0.0001, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
BOOT = 2000
SEED = 20261227
type Tails = tuple[Sequence[float], Sequence[float]]


def _prf(hits: float, found: int, actual: int) -> tuple:
    return (
        hits / found if found else None,
        hits / actual if actual else None,
        2 * hits / (found + actual) if found + actual else None,
    )


def partition(gold: Sequence[int], labels: Sequence[int]) -> dict:
    """Complete partitions only. VI in nats, pair-normalized unit-cost Binder."""
    n = len(gold)
    if (
        not 2 <= n <= 4096
        or len(labels) != n
        or any(
            not isinstance(x, (int, np.integer))
            or isinstance(x, (bool, np.bool_))
            or x < 0
            for seq in (gold, labels)
            for x in seq
        )
    ):
        raise ValueError("invalid partition")
    a, b = Counter(gold), Counter(labels)
    cells = Counter(zip(gold, labels, strict=True))
    pos, found, tp = (
        sum(math.comb(v, 2) for v in group.values()) for group in (a, b, cells)
    )
    pairs = math.comb(n, 2)
    fp, fn = found - tp, pos - tp
    f = [
        t
        for t in (
            _prf(tp, found, pos)[2],
            _prf(pairs - found - fn, pairs - found, pairs - pos)[2],
        )
        if t is not None
    ]
    left = {v: i for i, v in enumerate(a)}
    right = {v: i for i, v in enumerate(b)}
    # Sparse positive alignment with a private dummy for each unmatched gold cluster.
    rows, cols, data = [], [], []
    b3p = b3r = leap = lear = vi = 0.0
    for (x, y), z in cells.items():
        rows.append(left[x])
        cols.append(right[y])
        data.append(1 + 2 * z / (a[x] + b[y]))
        b3p += z * z / b[y]
        b3r += z * z / a[x]
        leap += z * (z - 1) / (b[y] - 1) if b[y] > 1 else int(a[x] == 1)
        lear += z * (z - 1) / (a[x] - 1) if a[x] > 1 else int(b[y] == 1)
        vi += z * math.log(a[x] * b[y] / (z * z))
    matrix = csr_matrix(
        (
            data + [1] * len(a),
            (rows + list(range(len(a))), cols + list(range(len(b), len(b) + len(a)))),
        ),
        shape=(len(a), len(b) + len(a)),
    )
    i, j = min_weight_full_bipartite_matching(matrix, maximize=True)
    similarity = float(matrix[i, j].sum()) - len(a)

    def harmonic(p: float, r: float) -> tuple:
        return p / n, r / n, 2 * p * r / ((p + r) * n) if p + r else 0.0

    return {
        "pair": _prf(tp, found, pos),
        "b3": harmonic(b3p, b3r),
        "ceafe": _prf(similarity, len(b), len(a)),
        "lea": harmonic(leap, lear),
        "blanc": sum(f) / len(f),
        "vi": vi / n,
        "binder": (fp + fn) / pairs,
        "contamination": sum(n > 1 for n in Counter(y for _, y in cells).values())
        / len(b),
        "fragmentation": sum(n > 1 for n in Counter(x for x, _ in cells).values())
        / len(a),
        "true_links": pos,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "false_merge_rate": fp / found if found else None,
        "false_split_rate": fn / pos if pos else None,
    }


def action_curve(trials: Sequence[tuple[float, dict | None]]) -> list[dict]:
    """Describe whole-partition deferral without selecting a threshold.

    Each trial has unit weight. A tie stays in the denominator but cannot
    contribute a selected action. These rates are descriptive, never approvals.
    """
    if not trials or any(not 0 <= risk <= 1 for risk, _ in trials):
        raise ValueError("invalid action risks")
    result = []
    for limit in (0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0):
        chosen = [v for risk, v in trials if risk <= limit and v is not None]
        n = len(chosen)
        result.append(
            {
                "max_posterior_binder": limit,
                "coverage": n / len(trials),
                "realized_binder": math.fsum(v["binder"] for v in chosen) / n
                if n
                else None,
                "any_false_merge": sum(v["fp"] > 0 for v in chosen) / n if n else None,
            }
        )
    return result


def _arrays(truth, probabilities, complements):
    y, p, q = (np.asarray(v, dtype=float) for v in (truth, probabilities, complements))
    if (
        not 0 < y.size <= 1_000_000
        or y.ndim != 1
        or not y.shape == p.shape == q.shape
        or not np.isin(y, [0.0, 1.0]).all()
        or not np.all((0 <= p) & (p <= 1) & (0 <= q) & (q <= 1))
        or not np.all(np.abs(p + q - 1) < 1e-10)
    ):
        raise ValueError("missing or inconsistent probabilities")
    return y, p, q


def _slope(y, p, q):
    if not np.all((p > 0) & (q > 0)) or np.ptp(y) == 0:
        return None, None
    x = np.log(p) - np.log(q)
    a, b = x[y == 0], x[y == 1]
    if min(a) >= max(b) or min(b) >= max(a):
        return None, None
    mean, sd = x.mean(), x.std()
    design = np.column_stack((np.ones(y.size), (x - mean) / sd))

    def score(theta):
        return (expit(design @ theta) - y) @ design / y.size

    fit = root(score, [math.log(y.mean() / (1 - y.mean())), 0.0])
    if not fit.success or not np.all(np.abs(fit.fun) < 1e-9):
        return None, None
    slope = float(fit.x[1] / sd)
    return float(fit.x[0] - mean * slope), slope


def scores(
    truth: Sequence[bool], probabilities: Sequence[float], complements: Sequence[float]
) -> dict:
    """Evaluate every supplied link. Keep zero-mass failures explicit in JSON."""
    y, p, q = _arrays(truth, probabilities, complements)
    mass = np.where(y, p, q)
    loss = float(-np.log(mass).mean()) if mass.min() > 0 else "infinite"
    intercept, slope = _slope(y, p, q)
    idx = np.searchsorted(EDGES[1:-1], p, side="right")
    bins = []
    error = 0.0
    for j in range(len(EDGES) - 1):
        m = idx == j
        if m.any():
            bins.append(
                [
                    EDGES[j],
                    EDGES[j + 1],
                    int(m.sum()),
                    float(p[m].mean()),
                    float(y[m].mean()),
                ]
            )
            error += abs(float((p[m] - y[m]).sum()))
    risk = []
    for threshold in (0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 1.0):
        # A rounded 1.0 can coexist with a strictly positive opposing tail.
        positive = (q == 0) if threshold == 1 else p >= threshold
        negative = ((p == 0) if threshold == 1 else q >= threshold) & ~positive
        kept = int((positive | negative).sum())
        fp = int((positive & (y == 0)).sum())
        fn = int((negative & (y == 1)).sum())
        risk.append(
            [
                threshold,
                kept / y.size,
                (fp + fn) / kept if kept else None,
                fp / int(positive.sum()) if positive.any() else None,
            ]
        )
    return {
        "n": y.size,
        "positive": int(y.sum()),
        "log_loss": loss,
        "brier": float(np.square(np.where(y, q, p)).mean()),
        "ece": error / y.size,
        "intercept": intercept,
        "slope": slope,
        "bins": bins,
        "risk_coverage": risk,
        "average_precision": float(average_precision_score(y, p)) if y.any() else None,
    }


def bootstrap(
    groups: Sequence[int],
    pairs: Sequence[tuple[int, int]],
    truth: Sequence[bool],
    predictions: dict[str, Tails],
    *,
    stream: int = 0,
) -> dict[str, np.ndarray]:
    """Rows are the point then 2,000 paired fixed-model entity draws. Columns are Brier and log-loss."""
    if not (
        2 <= len(groups) <= 864
        and 0 < len(pairs) <= 372816
        and len(pairs) == len(truth)
        and 1 <= len(predictions) <= 10
        and len(set(pairs)) == len(pairs)
        and all(0 <= i < j < len(groups) for i, j in pairs)
    ):
        raise ValueError("invalid bootstrap frame")
    _, units = np.unique(groups, return_inverse=True)
    a, b = units[np.asarray(pairs)].T
    same = a == b
    n = int(units.max() + 1)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, stream]))
    draws = rng.multinomial(n, np.full(n, 1 / n), size=BOOT)
    values = []
    for p, q in predictions.values():
        y, p, q = _arrays(truth, p, q)
        mass = np.where(y, p, q)
        with np.errstate(divide="ignore"):
            values.extend((np.square(np.where(y, q, p)), -np.log(mass)))
    matrix = np.column_stack(values)
    result = np.empty((BOOT + 1, matrix.shape[1]))
    result[0] = matrix.mean(axis=0)
    # A missing positive tail cannot support a finite log-loss contrast.
    invalid = ~np.isfinite(result[0])
    missing = {int(j): ~np.isfinite(matrix[:, j]) for j in np.flatnonzero(invalid)}
    matrix[~np.isfinite(matrix)] = 0
    for start in range(0, BOOT, 8):
        batch = draws[start : start + 8]
        weights = batch[:, a] * np.where(same, 1, batch[:, b])
        with np.errstate(invalid="ignore"):
            result[start + 1 : start + 1 + len(batch)] = (
                weights @ matrix
            ) / weights.sum(axis=1, keepdims=True)
        # A resample can legitimately omit all entities responsible for an
        # impossible observation. The point estimate itself stays infinite.
        for j, mask in missing.items():
            rows = np.flatnonzero(weights[:, mask].any(axis=1))
            result[start + 1 + rows, j] = np.inf
    return {key: result[:, 2 * i : 2 * i + 2] for i, key in enumerate(predictions)}


def intervals(draws: dict[str, np.ndarray]) -> dict:
    """Percentile intervals conditional on the fitted model and the sources."""

    def bounds(column):
        finite = column[np.isfinite(column)]
        return {
            "valid": len(finite),
            "interval": np.quantile(finite, [0.025, 0.975]).tolist()
            if len(finite) >= 0.95 * BOOT
            else None,
        }

    return {
        name: {
            key: bounds(draw[1:, k])
            | ({"interval": None} if not np.isfinite(draw[0, k]) else {})
            for k, key in enumerate(("brier", "log_loss"))
        }
        for name, draw in draws.items()
    }


def noninferiority(domains: dict[str, list[dict[str, np.ndarray]]]) -> dict:
    """Simultaneous one-sided standardized contrasts. Requires complete eligible controls."""
    denied = {"passed": False, "status": "indeterminate"}
    if len(domains) < 4:
        return denied
    columns = {}
    for domain, tasks in domains.items():
        if (
            not tasks
            or any(set(t) != set(tasks[0]) for t in tasks)
            or not {"prevalence", "v1", "splink", "v2"} <= tasks[0].keys()
        ):
            return denied
        means = {k: np.mean([t[k] for t in tasks], axis=0) for k in tasks[0]}
        for name, reference in means.items():
            if name == "v2":
                continue
            for margin in (0.02, 0.05):
                for i, metric in enumerate(("brier", "log_loss")):
                    columns[(domain, name, metric, margin)] = (
                        means["v2"][:, i] - (1 + margin) * reference[:, i]
                    )
    values = np.column_stack(list(columns.values()))
    if values.shape[0] != BOOT + 1 or not np.isfinite(values[0]).all():
        return denied
    point = values[0]
    valid = values[1:][np.isfinite(values[1:]).all(axis=1)]
    if len(valid) < 0.95 * BOOT:
        return denied
    sd = valid.std(axis=0, ddof=1)
    if not np.all(sd > 0):
        return denied
    q = float(np.quantile(np.max((point - valid) / sd, axis=1), 0.95))
    upper = dict(zip(columns, (point + q * sd).tolist(), strict=True))
    counts = {
        m: sum(
            all(v <= 0 for (d, _, _, a), v in upper.items() if d == domain and a == m)
            for domain in domains
        )
        for m in (0.02, 0.05)
    }
    return {
        "passed": counts[0.02] >= 4 and counts[0.05] == len(domains),
        "status": "estimated",
        "valid": len(valid),
        "upper": [[*key, value] for key, value in upper.items()],
    }


def risk_bound(errors: int, validations: int, *, independent: bool) -> float | None:
    """One-sided Clopper-Pearson upper bound for independent, predeclared decisions."""
    from scipy.stats import beta

    if not 0 <= errors <= validations:
        raise ValueError("invalid risk counts")
    if validations == 0 or not independent:
        return None
    if errors == validations:
        return 1.0
    return float(beta.ppf(0.95, errors + 1, validations - errors))
