"""Small exact laws and a full-panel exchangeable sensitivity study."""

import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from itertools import batched, combinations

import numpy as np
from li_splink.bridge import resolve
from metrics import potentials, reference
from ordered import ABSENT, calibrate, features
from partitions import Study
from retrieval import Population, procurement
from stability import F, I, ordered, report, scores


def support(n: int) -> I:
    if not 2 <= n <= 6:
        raise ValueError("oracle size")
    rows = [[0]]
    for _ in range(n - 1):
        rows = [[*row, b] for row in rows for b in range(max(row) + 2)]
    return np.array(rows)


def prior(worlds: I, rate: float, discount: float) -> F:
    """Ewens–Pitman with common prior pair probability across discounts."""
    theta = (1 - discount) / rate - 1
    mass = []
    for row in worlds:
        counts = Counter(row)
        top = math.prod(theta + i * discount for i in range(1, len(counts)))
        top *= math.prod(
            j - discount for size in counts.values() for j in range(1, size)
        )
        mass.append(top / math.prod(theta + i for i in range(1, len(row))))
    law = np.array(mass)
    if not math.isclose(law.sum(), 1) or not math.isclose(
        law[worlds[:, 0] == worlds[:, 1]].sum(), rate
    ):
        raise ValueError("EPPF")
    return law


def variation(worlds: I) -> F:
    def h(row: I) -> float:
        _, c = np.unique(row, return_counts=True)
        return float(-np.sum(c / len(row) * np.log(c / len(row))))

    n = worlds.shape[1]
    entropy = np.array([h(row) for row in worlds])
    joint = np.array([[h(a * n + b) for a in worlds] for b in worlds])
    return (2 * joint - entropy[:, None] - entropy[None, :]) / math.log(n)


def risks(law: F, links: F, vi: F) -> dict[str, F]:
    p = law @ links
    binder = ((1 - links) @ p + links @ (1 - p)) / len(p)
    signed = np.abs(links - (p > 0.5).astype(float)) @ np.abs(2 * p - 1) / len(p)
    np.testing.assert_allclose(signed + np.minimum(p, 1 - p).mean(), binder, atol=1e-12)
    return {
        "MAP": 1 - law,
        "Binder": binder,
        "VI": vi @ law,
        "correlation": signed + np.minimum(p, 1 - p).mean(),
    }


def oracle(data: Population, train: Population) -> None:
    n = 6
    worlds = support(n)
    if len(worlds) != 203:
        raise ValueError("Bell")
    a, b = np.triu_indices(n, 1)
    links = (worlds[:, a] == worlds[:, b]).astype(float)
    vi = variation(worlds)
    if not np.allclose(np.diag(vi), 0) or not math.isclose(vi[0, -1], 1):
        raise ValueError("VI")
    training = list(batched(range(len(train.rows)), n))
    rate = sum(
        (i, j) in train.truth for g in training for i, j in combinations(g, 2)
    ) / sum(math.comb(len(g), 2) for g in training)
    priors = {d: prior(worlds, rate, d) for d in (0.0, 0.5)}
    results: dict[str, list[F]] = defaultdict(list)
    targets = []
    summary: dict[str, Counter[str]] = defaultdict(Counter)
    truth = np.array(reference(len(data.rows), data.truth))
    for ids in batched(range(len(data.rows)), n, strict=True):
        local = truth[list(ids)]
        y = local[a] == local[b]
        targets.append(y)
        raw = None
        laws = {}
        for profile in ("pooled-llr/v1", "roster-llr/v2"):
            study = Study(tuple(data.rows[i] for i in ids), data.name)
            study.plan = replace(study.plan, pool=profile)
            with closing(sqlite3.connect(":memory:")) as db:
                result = resolve(db, study, study.plan, study.records)
            edges = potentials(result.exchange, n)
            energy = np.array(
                [edges.get((i, j), 0.0) for i, j in zip(a, b, strict=True)]
            )
            observed = {tuple(labels): p for labels, p in result.partitions}
            law = np.array([observed[tuple(row)] for row in worlds])
            oracle_mass = np.exp(links @ energy)
            np.testing.assert_allclose(
                law, oracle_mass / oracle_mass.sum(), atol=1e-12, rtol=0
            )
            laws[profile] = law
            full = energy * (
                len(a) if profile == "roster-llr/v2" else max(1, len(edges))
            )
            if raw is not None:
                np.testing.assert_allclose(raw, full, atol=1e-12, rtol=0)
            raw = full
        if raw is None:
            raise ValueError("energy")
        for d, pr in priors.items():
            tilted = pr * np.exp(links @ raw / len(a))
            laws[f"EP-{d}"] = tilted / tilted.sum()
        adj = np.zeros((n, n))
        adj[a, b] = raw
        weights = np.exp(adj + adj.T) * rate / (1 - rate)
        seq, _ = ordered(weights, np.arange(n))
        results["ordered"].append(seq)
        for key, law in laws.items():
            results[key].append(law @ links)
            for name, risk in risks(law, links, vi).items():
                stats = summary[key + "/" + name]
                best = np.flatnonzero(risk <= risk.min() + 1e-12)
                union = links[best].any(axis=0)
                forced = links[best].all(axis=0)
                stats["tied"] += int(len(best) > 1)
                stats["forced"] += int(forced.sum())
                stats["optional"] += int((union & ~forced).sum())
                stats["unsupported"] += int((union & (raw <= 0)).sum())
                stats["forced_tp"] += int((forced & y).sum())
                stats["forced_fp"] += int((forced & ~y).sum())
                if len(best) == 1 and risk.min() + 1e-12 < 0.20:
                    stats["retained"] += 1
                    stats["errors"] += int(np.any(forced != y))
                    stats["tp"] += int((forced & y).sum())
                    stats["fp"] += int((forced & ~y).sum())
    y = np.concatenate(targets)
    print(
        json.dumps(
            {
                "study": "exact",
                "pairs": len(y),
                "positives": int(y.sum()),
                "train_rate": rate,
                "losses": {k: scores(np.concatenate(v), y) for k, v in results.items()},
                "decisions": summary,
            },
            allow_nan=False,
        ),
        flush=True,
    )


def gibbs(
    energy: F, theta: float, d: float, seed: int, *, warm: int, keep: int
) -> tuple[F, F]:
    """Single-site random scan with Rao-Blackwellized pair estimates."""
    n = len(energy)
    z = np.arange(n)
    rng = np.random.default_rng(seed)
    sums = np.zeros_like(energy, dtype=np.longdouble)
    failures = np.zeros_like(energy, dtype=np.longdouble)
    for sweep in range(warm + keep):
        for j in rng.permutation(n):
            old = z[j]
            sizes = np.bincount(z, minlength=n)
            sizes[old] -= 1
            affinities = np.bincount(z, weights=energy[j], minlength=n)
            active = sizes > 0
            logw = np.full(n, -np.inf)
            logw[active] = np.log(sizes[active] - d) + affinities[active]
            new = int(np.argmin(sizes))
            logw[new] = math.log(theta + d * int(active.sum()))
            probs = np.exp(logw - logw.max())
            probs /= probs.sum()
            if sweep >= warm:
                sums[j] += probs[z]
                # Sum both tails independently. A large mass may round to one.
                other = np.zeros_like(probs)
                other[1:] = np.cumsum(probs[:-1])
                other[:-1] += np.cumsum(probs[:0:-1])[::-1]
                failures[j] += other[z]
            cumulative = probs.cumsum()
            z[j] = np.searchsorted(
                cumulative, rng.random() * cumulative[-1], side="right"
            )
    tri = np.triu_indices(n, 1)
    yes = (sums + sums.T)[tri]
    no = (failures + failures.T)[tri]
    total = yes + no
    np.testing.assert_allclose(total, 2 * keep, atol=1e-10, rtol=0)
    return (yes / total).astype(float), (no / total).astype(float)


def full(data: Population, train: Population) -> None:
    base = len(train.truth) / math.comb(len(train.rows), 2)
    odds = calibrate(train)
    bins = features(data.name, data.rows)
    n = len(data.rows)
    i, j = np.triu_indices(n, 1)
    _, entity = np.unique(reference(n, data.truth), return_inverse=True)
    y = entity[i] == entity[j]
    logbf = np.zeros((n, n))
    for u, v in zip(i, j, strict=True):
        logbf[u, v] = logbf[v, u] = math.log(
            odds.get(bins.get((u, v), ABSENT), base / (1 - base)) * (1 - base) / base
        )
    for d in (0.0, 0.5):
        theta = (1 - d) / base - 1
        tiny = support(4)
        l, r = np.triu_indices(4, 1)
        links = (tiny[:, l] == tiny[:, r]).astype(float)
        e = np.zeros((4, 4))
        e[l, r] = [6, 0, -1, 1, 1, 7]
        law = prior(tiny, base, d) * np.exp(links @ e[l, r])
        check, _ = gibbs(e + e.T, theta, d, 7861, warm=50, keep=3000)
        error = float(abs(check - law @ links / law.sum()).max())
        if error > 0.04:
            raise ValueError("small oracle")
        runs = [gibbs(logbf, theta, d, s, warm=40, keep=120) for s in (307, 1741)]
        diff = abs(runs[0][0] - runs[1][0])
        p, q = np.mean(runs, axis=0)
        print(
            json.dumps(
                {
                    "study": "SN-full",
                    "discount": d,
                    "oracle_error": error,
                    "chain_max": float(diff.max()),
                    "chain_positive_mae": float(diff[y].mean()),
                    "rounded_one": int((p == 1).sum()),
                    "estimate": report(p, y, entity, base, complement=q),
                },
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    train = procurement(development=True)
    data = procurement()
    oracle(data, train)
    full(data, train)
