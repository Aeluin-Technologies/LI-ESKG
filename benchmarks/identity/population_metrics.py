"""Full-roster evaluation only. Never publish an empirical Bayes action."""

import math
from collections import Counter
from collections.abc import Sequence
from typing import TypedDict

import numpy as np

from metrics import clusters, quality, score
from stability import F, I, report, scores

type World = tuple[int, ...]
type Sample = Sequence[tuple[World, float]]


class Action(TypedDict):
    """One bounded search. Ties withhold both a choice and its quality."""

    risk: float | None
    ties: int
    abstain: bool
    actions: int
    before_deferral: dict[str, object] | None


def canonical(row: Sequence[int]) -> World:
    """Identify a partition independently of its block identifiers."""
    labels: dict[int, int] = {}
    if any(
        not isinstance(x, (int, np.integer)) or isinstance(x, (bool, np.bool_)) or x < 0
        for x in row
    ):
        raise ValueError("invalid block")
    return tuple(labels.setdefault(int(x), len(labels)) for x in row)


def validated_draws(
    n: int, draws: Sequence[Sequence[int]], log_weights: Sequence[float]
) -> tuple[list[World], dict[World, float]]:
    """Retain repeated MCMC draws. Scores rank sampled MAP actions only."""
    if (
        not 2 <= n <= 1024
        or not 1 <= len(draws) <= 512
        or len(draws) != len(log_weights)
    ):
        raise ValueError("draw budget")
    worlds = []
    weights: dict[World, float] = {}
    for row, w in zip(draws, log_weights, strict=True):
        if len(row) != n or not math.isfinite(w):
            raise ValueError("draw shape")
        z = canonical(row)
        if abs(weights.setdefault(z, float(w)) - w) > 1e-10:
            raise ValueError("inconsistent scores")
        worlds.append(z)
    return worlds, weights


def sample_totals(prediction: World, sample: Sample) -> tuple[float, float, float]:
    """Estimate TP, predicted and reference link totals by inverse inclusion.

    Each sampled entity must be fully enumerated. Half the sum of its
    members' predicted degrees counts links across sample boundaries
    without treating unannotated records as separate entities.
    """
    sizes = Counter(prediction)
    seen: set[int] = set()
    hits = provided = actual = 0.0
    for members, pi in sample:
        if not members or not 0 < pi <= 1:
            raise ValueError("inclusion")
        found: Counter[int] = Counter()
        for i in members:
            if not 0 <= i < len(prediction) or i in seen:
                raise ValueError("sample overlap or range")
            seen.add(i)
            found[prediction[i]] += 1
            provided += (sizes[prediction[i]] - 1) / (2 * pi)
        hits += sum(math.comb(x, 2) for x in found.values()) / pi
        actual += math.comb(len(members), 2) / pi
    return hits, provided, actual


def sampled(truth: World, prediction: World) -> dict[str, object]:
    """Synthetic annotation exercise on the census, independent of the model.

    Include each record with probability .35 and annotate its entire entity.
    The ratio of estimated totals is not generally unbiased.
    """
    rng = np.random.default_rng(2831)
    groups = clusters(truth)
    sampled_groups = [
        (tuple(sorted(g)), 1 - 0.65 ** len(g))
        for g in groups
        if rng.random() < 1 - 0.65 ** len(g)
    ]
    totals = sample_totals(prediction, sampled_groups)
    return {"entities": len(sampled_groups), "totals": totals, "pair": score(*totals)}


def losses(truth: World, prediction: World) -> dict[str, float]:
    """Count all unordered pairs. Average BLANC F1 over defined classes."""
    n = len(truth)
    cells = Counter(zip(truth, prediction, strict=True))
    gold = Counter(truth)
    found = Counter(prediction)
    tp = sum(math.comb(x, 2) for x in cells.values())
    pos = sum(math.comb(x, 2) for x in gold.values())
    proposed = sum(math.comb(x, 2) for x in found.values())
    pairs = math.comb(n, 2)
    tn = pairs - pos - proposed + tp
    f = (score(tp, proposed, pos)[2], score(tn, pairs - proposed, pairs - pos)[2])
    defined = [v for v in f if v is not None]
    vi = math.fsum(
        x * math.log(gold[g] * found[h] / (x * x)) for (g, h), x in cells.items()
    )
    return {
        "blanc": sum(defined) / len(defined),
        "binder": (pos + proposed - 2 * tp) / pairs,
        "vi": vi / (n * math.log(n)),
    }


def joint_stats(labels: I) -> tuple[F, F]:
    """Rowwise pairs and entropy without allocating a dense contingency cube."""
    d, n = labels.shape
    ordered = np.sort(labels, axis=1)
    # Each run of equal intersection labels is a single nonempty cell.
    row, start = np.nonzero(
        np.column_stack((np.ones(d, dtype=bool), np.diff(ordered, axis=1) != 0))
    )
    count = np.diff(np.r_[row * n + start, n * d])
    pairs = np.bincount(row, weights=count * (count - 1) / 2, minlength=d)
    entropy = (
        math.log(n) - np.bincount(row, weights=count * np.log(count), minlength=d) / n
    )
    return pairs, entropy


def consensus(draws: I, threshold: float) -> World:
    """Add one feasible greedy clique cover, without requiring candidate edges."""
    n = draws.shape[1]
    result: list[int] = []
    groups: list[list[int]] = []
    for i in range(n):
        support = np.mean(draws[:, :i] == draws[:, i, None], axis=0)
        target = next(
            (
                k
                for k, members in enumerate(groups)
                if all(support[j] > threshold for j in members)
            ),
            len(groups),
        )
        if target == len(groups):
            groups.append([])
        groups[target].append(i)
        result.append(target)
    return tuple(result)


def decisions(
    truth: World, worlds: list[World], weights: dict[World, float], converged: bool
) -> dict[str, Action]:
    """Minimize empirical losses on draws plus three feasible proposals.

    MAP ranks only sampled states by log target, estimating zero-one risk
    by draw frequency. No renormalization on observed support. Expected
    VI uses complete draws. Binder normalizes by pairs and by merge cost.
    """
    n = len(truth)
    d = len(worlds)
    frequencies = Counter(worlds)
    support = np.array(list(frequencies), dtype=np.int64)
    mass = np.array(list(frequencies.values()), dtype=float) / d
    width = math.comb(n, 2)
    actual, h = joint_stats(support)
    full = np.array(worlds, dtype=np.int64)
    candidates = dict.fromkeys(
        [*weights, tuple(range(n)), consensus(full, 0.5), consensus(full, 0.8)]
    )
    risks: dict[str, dict[World, float]] = {"Binder": {}, "asymmetric": {}, "VI": {}}
    for z in candidates:
        row = np.array([z], dtype=np.int64)
        provided, g = joint_stats(row)
        tp, joint = joint_stats(support * n + row)
        fp = float((provided[0] - tp) @ mass)
        fn = float((actual - tp) @ mass)
        risks["Binder"][z] = (fp + fn) / width
        risks["asymmetric"][z] = (fp + fn / 4) / width
        risks["VI"][z] = max(0.0, float((2 * joint - h - g[0]) @ mass) / math.log(n))
    risks["MAP"] = {z: -x for z, x in weights.items()}
    result: dict[str, Action] = {}
    cache: dict[World, dict[str, object]] = {}
    for name, values in risks.items():
        minimum = min(values.values())
        # Bound sensitivity to summing prior terms, background and up to
        # choose(n,2) corrections of magnitude <=512 in different orders.
        # Only the unnormalized MAP score uses this conservative tolerance.
        terms = width + 2 * n
        tolerance = (
            4 * math.ulp(1.0) * terms * (768 * width + 32 * n)
            if name == "MAP"
            else 1e-12
        )
        best = [z for z, v in values.items() if v <= minimum + tolerance]
        risk: float | None = minimum
        before = None
        if name == "MAP":
            risk = 1 - frequencies[best[0]] / d if len(best) == 1 else None
        if len(best) == 1:
            z = best[0]
            if z not in cache:
                cache[z] = {
                    **quality(truth, z),
                    **losses(truth, z),
                    "sample": sampled(truth, z),
                    "tp": sum(
                        math.comb(x, 2)
                        for x in Counter(zip(truth, z, strict=True)).values()
                    ),
                    "links": sum(math.comb(x, 2) for x in Counter(z).values()),
                }
            before = cache[z]
        result[name] = {
            "risk": risk,
            "ties": len(best),
            "actions": len(values),
            "abstain": not converged
            or len(best) != 1
            or risk is None
            or risk + 1e-12 >= 0.20,
            "before_deferral": before,
        }
    return result


def evaluate(
    truth: Sequence[int],
    draws: Sequence[Sequence[int]],
    log_weights: Sequence[float],
    p: F,
    q: F,
    base: float,
    converged: bool,
) -> dict[str, object]:
    """Score the census with Rao-Blackwell tails, then review the joint draws.

    Inputs p and q follow the strict upper triangle in original row order.
    Bootstrap at the entity level with fitted predictions fixed, sharing
    the seed across comparisons. Intervals do not include MCMC uncertainty.
    """
    n = len(truth)
    worlds, weights = validated_draws(n, draws, log_weights)
    gold = canonical(truth)
    if (
        p.shape != (math.comb(n, 2),)
        or p.shape != q.shape
        or not 0 < base < 1
        or type(converged) is not bool
    ):
        raise ValueError("evaluation input")
    if not np.all((0 < p) & (p <= 1) & (0 < q) & (q <= 1)) or not np.allclose(
        p + q, 1.0, rtol=0.0, atol=1e-14
    ):
        raise ValueError("probability tails")
    entity = np.array(gold, dtype=np.int64)
    a, b = np.triu_indices(n, 1)
    y = entity[a] == entity[b]
    return {
        "baseline": scores(np.full(len(p), base, dtype=float), y),
        "probability": report(p, y, entity, base, complement=q),
        "draws": len(worlds),
        "support": len(weights),
        "defer": 0.2,
        "decisions": decisions(gold, worlds, weights, converged),
    }
