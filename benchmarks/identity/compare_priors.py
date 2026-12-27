"""Matched exact priors. Keep the candidate union and all edge weights fixed."""

import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from itertools import batched, combinations

import licorne
import numpy as np
from exchangeable import prior, risks, support, variation
from li_splink.bridge import PartitionSpec, resolve
from metrics import potentials, reference
from ordered import panels
from partitions import Study
from retrieval import Population
from stability import B, F, I, scores


def geometric(worlds: I, success: int, poisson: bool) -> F:
    """Independent factorial formula conditional on the sum of cluster sizes."""
    p = success / 1e6
    n = worlds.shape[1]
    result = []
    for row in worlds:
        sizes = Counter(row)
        k = len(sizes)
        count = n**k if poisson else math.factorial(k)
        result.append(
            count
            * p**k
            * (1 - p) ** (n - k)
            * math.prod(math.factorial(s) for s in sizes.values())
        )
    weights = np.array(result)
    return weights / weights.sum()


def match_rate(worlds: I, rate: float, poisson: bool) -> int:
    """Hold the six-row prior pair rate fixed to nearest ppm resolution."""
    joined = worlds[:, 0] == worlds[:, 1]

    def probability(x: int) -> float:
        return float(geometric(worlds, x, poisson)[joined].sum())

    lo, hi = 1, 999_999
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if probability(mid) > rate:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda x: abs(probability(x) - rate))


def groups(panel: Population, n: int) -> list[tuple[int, ...]]:
    order = sorted(range(len(panel.rows)), key=lambda i: (panel.rows[i].name, i))
    return [g for g in batched(order, n) if len(g) == n]


def calibrate(train: Population) -> tuple[float, dict[str, PartitionSpec]]:
    folds = groups(train, 6)
    hits = sum(
        tuple(sorted(edge)) in train.truth for g in folds for edge in combinations(g, 2)
    )
    rate = hits / (15 * len(folds))
    if not 0 < rate < 0.5:
        raise ValueError("development rate")
    theta = round((1 / rate - 1) * 1e6)
    concentration = round((0.5 / rate - 1) * 1e6 / 6)
    worlds = support(6)
    return rate, {
        "dp": PartitionSpec(
            "ep-v1", profile="general_clustering", theta_ppm=theta, discount_ppm=0
        ),
        "py": PartitionSpec(
            "ep-v1",
            profile="general_clustering",
            theta_ppm=6 * concentration,
            discount_ppm=500_000,
        ),
        "mep": PartitionSpec("mep-v1", lambda_ppm=concentration, discount_ppm=500_000),
        "esc": PartitionSpec(
            "esc-geometric-v1", success_ppm=match_rate(worlds, rate, False)
        ),
        "kolchin": PartitionSpec(
            "kolchin-geometric-v1",
            rate_ppm=1_000_000,
            success_ppm=match_rate(worlds, rate, True),
        ),
    }


def independent(worlds: I, spec: PartitionSpec) -> F:
    if spec.success_ppm is not None:
        return geometric(worlds, spec.success_ppm, spec.rate_ppm is not None)
    if spec.discount_ppm is None:
        raise ValueError("discount")
    d = spec.discount_ppm / 1e6
    theta = (spec.theta_ppm or worlds.shape[1] * (spec.lambda_ppm or 0)) / 1e6
    return prior(worlds, (1 - d) / (theta + 1), d)


def compare(panel: Population, train: Population, n: int) -> None:
    rate, models = calibrate(train)
    worlds = support(n)
    a, b = np.triu_indices(n, 1)
    links = (worlds[:, a] == worlds[:, b]).astype(float)
    vi = variation(worlds)
    priors = {k: independent(worlds, s) for k, s in models.items()}
    rates = {k: float(mass @ links[:, 0]) for k, mass in priors.items()}
    if n == 6 and max(abs(r - rate) for r in rates.values()) > 1e-5:
        raise ValueError("unmatched prior")
    ids = groups(panel, n)
    if len(ids) * n != len(panel.rows):
        raise ValueError("short test cohort")
    _, entity = np.unique(reference(len(panel.rows), panel.truth), return_inverse=True)
    truth = entity[np.array(ids)]
    y = truth[:, a] == truth[:, b]
    decisions: dict[str, Counter[str]] = defaultdict(Counter)
    predictions: dict[str, list[F]] = defaultdict(list)
    work: Counter[str] = Counter()
    for group, actual in zip(ids, y, strict=True):
        study = Study(tuple(panel.rows[i] for i in group), panel.name)
        study.plan = replace(study.plan, pool="roster-llr/v2")
        with closing(sqlite3.connect(":memory:")) as db:
            result = resolve(db, study, study.plan, study.records)
        # One frozen v2 projection. Apply the previously fitted slope, never
        # the historical block reward, which would add a second prior.
        weights = {key: 6 * v for key, v in potentials(result.exchange, n).items()}
        edges = [(i, j, w) for (i, j), w in sorted(weights.items())]
        energy = np.array([weights.get(key, 0.0) for key in zip(a, b, strict=True)])
        likelihood = np.exp(links @ energy)
        for key, spec in models.items():
            request = json.dumps(
                {
                    "selection": spec.wire(),
                    "n": n,
                    "pairs": edges,
                    "defer": 0.2,
                    "merge_cost": 4,
                },
                allow_nan=False,
            )
            out = json.loads(licorne.partition_review(request))
            if out["selection"] != spec.wire():
                raise ValueError("model substitution")
            work[key] += out["work"]
            law = priors[key] * likelihood
            law /= law.sum()
            native = {tuple(labels): p for labels, p in out["worlds"]}
            np.testing.assert_allclose(
                [native[tuple(row)] for row in worlds], law, atol=1e-12, rtol=0
            )
            p = np.array([v for _, _, v in out["marginals"]])
            np.testing.assert_allclose(p, law @ links, atol=1e-12, rtol=0)
            predictions[key].append(p)
            costs = risks(law, links, vi)
            costs["asymmetric"] = ((1 - links) @ p / 4 + links @ (1 - p)) / len(p)
            for name, risk in costs.items():
                answer = out["decisions"][name.lower()]
                stats = decisions[key + "/" + name]
                best = np.flatnonzero(risk <= risk.min() + 1e-12)
                if abs(answer["risk"] - risk.min()) > 1e-11:
                    raise ValueError("loss mismatch")
                expected = {tuple(worlds[i]) for i in best}
                chosen = {tuple(out["worlds"][i][0]) for i in answer["minima"]}
                if chosen != expected:
                    raise ValueError("optima mismatch")
                kept = answer["recommendation"] is not None
                if kept != (len(expected) == 1 and risk.min() + 1e-12 < 0.2):
                    raise ValueError("abstention")
                stats["tied"] += int(len(expected) > 1)
                stats["retained"] += int(kept)
                forced = links[best].all(axis=0)
                stats["forced_tp"] += int((forced & actual).sum())
                stats["forced_fp"] += int((forced & ~actual).sum())
                stats["tp"] += int(kept) * int((forced & actual).sum())
                stats["fp"] += int(kept) * int((forced & ~actual).sum())
    if len(set(work.values())) != 1:
        raise ValueError("different search work")
    vectors = {key: np.concatenate(rows) for key, rows in predictions.items()}
    if n == 6:
        np.testing.assert_allclose(vectors["py"], vectors["mep"], atol=1e-12, rtol=0)
    print(
        json.dumps(
            {
                "panel": panel.name,
                "training": train.name,
                "n": n,
                "groups": len(ids),
                "local_pairs": y.size,
                "positive": int(y.sum()),
                "outside": len(panel.truth) - int(y.sum()),
                "training_rate": rate,
                "models": {k: s.wire() for k, s in models.items()},
                "rates": rates,
                "work": work,
                "decisions": decisions,
                "scores": bootstrap(
                    vectors, y.ravel(), truth[:, a].ravel(), truth[:, b].ravel()
                ),
            },
            allow_nan=False,
            sort_keys=True,
        ),
        flush=True,
    )


def bootstrap(vectors: dict[str, F], y: B, u: I, v: I) -> dict[str, object]:
    """Resample entity clusters jointly, keeping the cohort edges fixed."""
    total = int(max(u.max(), v.max())) + 1
    rng = np.random.default_rng(9072)
    counts = rng.multinomial(total, np.full(total, 1 / total), size=500)
    weights = counts[:, u] * np.where(u == v, 1, counts[:, v])
    if (weights.sum(axis=1) == 0).any():
        raise ValueError("empty bootstrap")
    weights = weights / weights.sum(axis=1, keepdims=True)
    losses = {
        k: weights @ (-np.where(y, np.log(p), np.log1p(-p))) for k, p in vectors.items()
    }

    def interval(x: F) -> list[float]:
        return np.quantile(x, [0.025, 0.975]).tolist()

    return {
        k: {
            **scores(p, y),
            "loss_ci95": interval(losses[k]),
            "delta_dp_ci95": interval(losses[k] - losses["dp"]),
        }
        for k, p in vectors.items()
    }


if __name__ == "__main__":
    for development, test in panels():
        if test.name in {"sn", "restaurant"}:
            for size in (6, 3):
                compare(test, development, size)
