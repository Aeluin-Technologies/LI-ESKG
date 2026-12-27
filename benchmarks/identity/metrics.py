"""Exact bounded cluster evaluation. Labels never enter retrieval or inference."""

import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import combinations

type Cluster = frozenset[int]
type Score = tuple[float | None, float | None, float | None]
type Potentials = dict[tuple[int, int], float]


def potentials(exchange: str, size: int) -> Potentials:
    """Read the actual scored union from the local resolver's journal export."""
    data: object = json.loads(exchange)
    match data:
        case {
            "proposal": {
                "status": "Exact",
                "omitted_mass_bound": 0,
                "candidates": list(edges),
                "basis": {"scores": list(scores)},
            }
        }:
            pass
        case _:
            raise ValueError("missing exact journal")
    values: Potentials = {}
    for row in scores:
        match row:
            case {
                "left": int(i),
                "right": int(j),
                "log_potential": float(v),
            } if (
                type(i) is int
                and type(j) is int
                and 0 <= i < j < size
                and math.isfinite(v)
            ):
                values[i, j] = v
            case _:
                raise ValueError("invalid journal score")
    expected = [list(pair) for pair in sorted(values)]
    if len(values) != len(scores) or edges != expected:
        raise ValueError("inconsistent candidate union")
    return values


class MapAudit:
    """Count first-MAP links also present in every exactly tied maximum."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.forced = [0] * 4
        self.optional = [0] * 4

    def add(
        self,
        truth: Sequence[int],
        law: Sequence[tuple[list[int], float]],
        scores: Potentials,
    ) -> None:
        """Use original native probabilities, without rounding or rescoring."""
        first, mass = law[0]
        maxima = [labels for labels, p in law if p == mass]
        c = self.counts
        c["tied_cohorts"] += len(maxima) > 1
        c["candidates"] += len(scores)
        for i, j in combinations(range(len(truth)), 2):
            same = truth[i] == truth[j]
            value = scores.get((i, j))
            c["local_positive"] += same
            c["candidate_positive"] += same and value is not None
            if first[i] != first[j]:
                continue
            forced = all(row[i] == row[j] for row in maxima)
            if same:
                c["forced_tp"] += forced
                c["candidate_tp"] += value is not None
                c["induced_tp"] += value is None
            else:
                bins = self.forced if forced else self.optional
                if value is None:
                    bins[3] += 1
                elif value == 0:
                    bins[2] += 1
                else:
                    bins[0 if value > 0 else 1] += 1

    def report(self, positives: int) -> dict[str, object]:
        """Return aggregate diagnostics only, with null for undefined recall."""
        c = self.counts
        local, hits = c["local_positive"], c["candidate_positive"]
        if not 0 <= hits <= local <= positives:
            raise ValueError("inconsistent denominators")
        return {
            "tied_cohorts": c["tied_cohorts"],
            "candidates": c["candidates"],
            "local_positive": local,
            "candidate_positive": hits,
            "candidate_recall": hits / positives if positives else None,
            "within_cohort_recall": hits / local if local else None,
            "candidate_tp": c["candidate_tp"],
            "conditional_recall": c["candidate_tp"] / hits if hits else None,
            "induced_tp": c["induced_tp"],
            "forced_tp": c["forced_tp"],
            "forced_fp": self.forced.copy(),
            "optional_fp": self.optional.copy(),
        }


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
