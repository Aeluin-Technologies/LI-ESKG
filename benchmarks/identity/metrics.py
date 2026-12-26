"""Exact bounded cluster evaluation. Labels never enter retrieval or inference."""

import math
from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations

type Cluster = frozenset[int]
type Score = tuple[float | None, float | None, float | None]


def align(weights: list[list[float]]) -> float:
    """Maximum-weight one-to-one matching by primal-dual augmenting paths."""
    n = len(weights)
    if n > 1024 or any(len(row) != n for row in weights):
        raise ValueError("assignment shape")
    # Row and column zero are sentinels. Each pass inserts exactly one row.
    u, v = [0.0] * (n + 1), [0.0] * (n + 1)
    matching = [0] * (n + 1)
    for i in range(1, n + 1):
        matching[0] = i
        slack = [math.inf] * (n + 1)
        prev = [0] * (n + 1)
        seen = [False] * (n + 1)
        j = 0
        while matching[j]:
            seen[j] = True
            r = matching[j]
            delta, nxt = math.inf, 0
            for k, weight in enumerate(weights[r - 1], 1):
                if seen[k]:
                    continue
                residual = -weight - u[r] - v[k]
                if residual < slack[k]:
                    slack[k], prev[k] = residual, j
                if slack[k] < delta:
                    delta, nxt = slack[k], k
            if not math.isfinite(delta):
                raise ValueError("assignment values")
            for k, active in enumerate(seen):
                if active:
                    u[matching[k]] += delta
                    v[k] -= delta
                else:
                    slack[k] -= delta
            j = nxt
        while j:
            matching[j] = matching[prev[j]]
            j = prev[j]
    return math.fsum(weights[r - 1][j] for j, r in enumerate(matching[1:]))


def clusters(labels: Sequence[int]) -> list[Cluster]:
    groups: dict[int, set[int]] = defaultdict(set)
    for i, label in enumerate(labels):
        groups[label].add(i)
    return [frozenset(group) for group in groups.values()]


def score(num: float, proposed: float, true: float) -> Score:
    return (
        num / proposed if proposed else None,
        num / true if true else None,
        2 * num / (proposed + true) if proposed + true else None,
    )


def harmonic(p: float, r: float) -> Score:
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def directional(
    left: list[Cluster], right: list[Cluster]
) -> tuple[float, float, float]:
    """B³, LEA and fraction of clusters containing a cross-cluster link."""
    b3, lea, affected = 0.0, 0.0, 0
    size = sum(map(len, left))
    for group in left:
        overlaps = [len(group & other) for other in right if group & other]
        affected += int(len(overlaps) > 1)
        b3 += sum(x * x for x in overlaps) / len(group)
        if len(group) == 1:
            lea += int(group in right)
        else:
            lea += (
                len(group)
                * sum(math.comb(x, 2) for x in overlaps)
                / math.comb(len(group), 2)
            )
    return b3 / size, lea / size, affected / len(left)


def quality(
    labels: Sequence[int], predictions: Sequence[int]
) -> dict[str, Score | float | None]:
    """All mentions retained, including singletons and cross-cohort splits."""
    if not labels or len(labels) != len(predictions) or len(labels) > 1024:
        raise ValueError("invalid panel")
    gold, found = clusters(labels), clusters(predictions)
    b3p, lp, merges = directional(found, gold)
    b3r, lr, splits = directional(gold, found)
    tp = sum(math.comb(len(a & b), 2) for a in found for b in gold)
    positives = sum(math.comb(len(g), 2) for g in gold)
    provided = sum(math.comb(len(g), 2) for g in found)
    n = max(len(found), len(gold))
    weights = [[0.0] * n for _ in range(n)]
    for i, a in enumerate(found):
        for j, b in enumerate(gold):
            weights[i][j] = 2 * len(a & b) / (len(a) + len(b))
    return {
        "pair": score(tp, provided, positives),
        "false_merge": (provided - tp) / provided if provided else None,
        "false_split": (positives - tp) / positives if positives else None,
        "clusters_merged": merges,
        "clusters_split": splits,
        "b3": harmonic(b3p, b3r),
        "lea": harmonic(lp, lr),
        "ceafe": score(align(weights), len(found), len(gold)),
    }


def reference(size: int, truth: frozenset[tuple[int, int]]) -> list[int]:
    """Require complete pair labels before forming reference equivalence classes."""
    group = list(range(size))
    for i, j in sorted(truth):
        a, b = group[i], group[j]
        if a != b:
            group = [a if k == b else k for k in group]
    if sum(a == b for a, b in combinations(group, 2)) != len(truth):
        raise ValueError("incomplete reference partition")
    return group
