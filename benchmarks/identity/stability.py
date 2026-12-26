"""Fixed-roster order sensitivity and entity-resampled scoring on BuildBuddy."""

import itertools
import json
import math
from dataclasses import replace

import licorne
import numpy as np
from metrics import reference
from numpy.typing import NDArray
from ordered import ABSENT, calibrate, features, panels
from retrieval import Population

type F = NDArray[np.float64]
type I = NDArray[np.int64]
type B = NDArray[np.bool_]


def ordered(weights: F, order: I) -> tuple[F, I]:
    """Always return upper-triangle pairs in the ORIGINAL reference order."""
    n = len(order)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("permutation")
    matrix = weights[np.ix_(order, order)]
    labels, _, pairs = licorne.ordered_panel(
        tuple(tuple(row[:j].tolist()) for j, row in enumerate(matrix))
    )
    values = np.asarray(pairs)
    i, j = np.tril_indices(n, -1)
    if not (np.array_equal(values[:, 0], j) and np.array_equal(values[:, 1], i)):
        raise ValueError("triangle")
    square = np.zeros_like(matrix)
    square[order[i], order[j]] = values[:, 2]
    square[order[j], order[i]] = values[:, 2]
    return square[np.triu_indices(n, 1)], np.array(labels)[np.argsort(order)]


def ranking(p: F, y: B) -> float:
    """Step integral of precision with respect to recall, grouped by ties."""
    idx = np.argsort(-p)
    ends = np.flatnonzero(np.r_[np.diff(p[idx]) != 0, True])
    tp = np.cumsum(y[idx])[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / tp[-1])


def scores(p: F, y: B, complement: F | None = None) -> dict[str, float]:
    q = 1 - p if complement is None else complement
    np.testing.assert_allclose(p + q, 1.0, rtol=0, atol=1e-14)
    if (
        len(p) != len(y)
        or not np.all((0 < p) & (0 < q) & (p <= 1) & (q <= 1))
        or not y.any()
    ):
        raise ValueError("support")
    return {
        "brier": float(np.mean(np.where(y, q, p) ** 2)),
        "logloss": float(-np.mean(np.where(y, np.log(p), np.log(q)))),
        "pr_auc_step": ranking(p, y),
    }


def bootstrap_weights(entity: I, counts: I) -> I:
    a, b = np.triu_indices(len(entity), 1)
    return counts[entity[a]] * np.where(entity[a] == entity[b], 1, counts[entity[b]])


def intervals(
    p: F, y: B, entity: I, base: float, complement: F | None = None
) -> dict[str, object]:
    """Paired entity bootstrap with fixed predictions and fitted parameters."""
    rng = np.random.default_rng(413181)
    n = int(entity.max()) + 1
    a, b = np.triu_indices(len(entity), 1)
    u, v = entity[a], entity[b]
    q = 1 - p if complement is None else complement
    x = np.stack(
        (
            np.where(y, q, p) ** 2,
            -np.where(y, np.log(p), np.log(q)),
            (base - y) ** 2,
            -np.where(y, math.log(base), math.log1p(-base)),
        )
    )
    out = []
    order = np.argsort(-p)
    boundaries = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    for _ in range(500):
        count = np.bincount(rng.integers(n, size=n), minlength=n)
        w = count[u] * np.where(u == v, 1, count[v])
        if not w[y].sum():
            continue
        bs, ll, b0, l0 = x @ w / w.sum()
        seen = np.cumsum(w[order])[boundaries]
        hits = np.cumsum((w * y)[order])[boundaries]
        ap = (np.diff(np.r_[0, hits]) * (hits / np.maximum(1, seen))).sum() / hits[-1]
        out.append((bs, ll, bs - b0, ll - l0, ap))
    if len(out) < 490:
        raise ValueError("bootstrap")
    return {
        "valid": len(out),
        "ci95": np.quantile(out, [0.025, 0.975], axis=0).T.tolist(),
    }


def report(
    p: F, y: B, entity: I, base: float, *, complement: F | None = None
) -> dict[str, object]:
    cuts = [0, 0.0001, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]
    bins = []
    for lo, hi in itertools.pairwise(cuts):
        select = (p >= lo) & ((p < hi) | ((hi == 1) & (p == 1)))
        if select.any():
            bins.append(
                [
                    lo,
                    hi,
                    int(select.sum()),
                    float(p[select].mean()),
                    float(y[select].mean()),
                ]
            )
    risk = []
    for t in (0.5, 0.75, 0.9, 0.95, 0.99):
        accepted = np.maximum(p, 1 - p) >= t
        links = p >= t
        risk.append(
            [
                t,
                float(accepted.mean()),
                float(((p >= 0.5) != y)[accepted].mean()) if accepted.any() else None,
                int(links.sum()),
                float((~y[links]).mean()) if links.any() else None,
            ]
        )
    return {
        **scores(p, y, complement),
        **intervals(p, y, entity, base, complement),
        "reliability": bins,
        "risk": risk,
    }


def evaluate(train: Population, test: Population) -> dict[str, object]:
    """No changes to fitted scores or support between permutations."""
    odds = calibrate(train)
    base = len(train.truth) / math.comb(len(train.rows), 2)
    n = len(test.rows)
    i, j = np.triu_indices(n, 1)
    truth = np.array(reference(n, test.truth))
    _, entity = np.unique(truth, return_inverse=True)
    y = truth[i] == truth[j]

    def matrix(data: Population) -> F:
        bins = features(data.name, data.rows)
        a = np.full((n, n), odds.get(ABSENT, base / (1 - base)))
        for (u, v), key in bins.items():
            a[u, v] = a[v, u] = odds.get(key, base / (1 - base))
        return a

    weights = matrix(test)
    p, labels = ordered(weights, np.arange(n))
    if test.name == "sn" and not math.isclose(
        scores(p, y)["logloss"], 0.0024394746823626825, rel_tol=1e-10
    ):
        raise ValueError("historical comparison")
    joined = labels[i] == labels[j]
    output: dict[str, object] = {
        "panel": test.name,
        "pairs": len(y),
        "true": int(y.sum()),
        "baseline_rate": base,
        "null": scores(np.full(len(y), base), y),
        "ordered": report(p, y, entity, base),
    }
    sizes = np.bincount(entity)[entity[i]]
    output["sizes"] = [
        [int(s), int((y & (sizes == s)).sum()), float(p[y & (sizes == s)].mean())]
        for s in np.unique(sizes[y])
    ]
    masked = np.random.default_rng(835903).choice(n, n // 5, replace=False)
    rows = tuple(
        replace(r, name="") if k in masked else r for k, r in enumerate(test.rows)
    )
    missing, _ = ordered(matrix(replace(test, rows=rows)), np.arange(n))
    output["masked_name"] = scores(missing, y)
    if test.name != "sn":
        return output
    rng = np.random.default_rng(304729)
    runs = []
    total = np.zeros_like(p)
    low, high = p.copy(), p.copy()
    unique = set()
    for _ in range(100):
        order = rng.permutation(n)
        unique.add(order.tobytes())
        q, action = ordered(weights, order)
        total += q
        low = np.minimum(low, q)
        high = np.maximum(high, q)
        diff = np.abs(q - p)
        pred = action[i] == action[j]
        tp = int((y & pred).sum())
        runs.append(
            [
                *scores(q, y).values(),
                float(diff.mean()),
                float(diff[y].mean()),
                float(diff.max()),
                int((diff >= 0.1).sum()),
                int((pred != joined).sum()),
                tp,
                int(pred.sum()) - tp,
                2 * tp / int(y.sum() + pred.sum()),
            ]
        )
    if len(unique) != 100:
        raise ValueError("duplicate permutation")
    output["permutations"] = runs
    output["range"] = np.quantile(runs, [0, 0.5, 1], axis=0).tolist()
    output["range_over_point_one"] = int(((high - low) >= 0.1).sum())
    output["mixture"] = report(total / 100, y, entity, base)
    return output


if __name__ == "__main__":
    for train, test in panels():
        print(
            json.dumps(evaluate(train, test), allow_nan=False, sort_keys=True),
            flush=True,
        )
