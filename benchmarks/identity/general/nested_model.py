"""Private K2 host. This module never consumes prediction labels."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement

import licorne
import numpy as np
from scipy.special import logsumexp

from .key_model import Depth, Dictionary, Exact, key, project
from .public import SPEC
from .sources import Row

CELLS = {
    "joint": (0.5, 0.5, 0.0),
    "equal": (0.25, 0.25, 1 / 3),
    "partial": (0.5, 0.5, 0.5),
    "low_low": (0.25, 0.25, 0.5),
    "low_high": (0.25, 0.75, 0.5),
    "high_low": (0.75, 0.25, 0.5),
    "high_high": (0.75, 0.75, 0.5),
}
PRIORS = {
    "pooled": {"low_low": 0.5, "high_high": 0.5},
    "hierarchical": {
        "low_low": 5 / 16,
        "low_high": 3 / 16,
        "high_low": 3 / 16,
        "high_high": 5 / 16,
    },
}
PROJECTIONS = {"first": (3, 0), "second": (0, 3)}


def source_design(
    labels: list[int], training: list[int], sources: list[int]
) -> list[str]:
    """Independently recover the grid classes by products of rate numerators."""
    blocks = {}
    for s, k in zip(training, labels, strict=True):
        blocks.setdefault(k, Counter())[s] += 1

    def products(groups):
        return {
            (s, t)
            for g in groups
            for s, t in combinations_with_replacement((0, 1), 2)
            if g[s] and g[t] and (s != t or g[s] >= 2)
        }

    def describe(marks):
        columns = {}
        signature = []
        for pair in ((1, 1), (1, 3), (3, 1), (3, 3)):
            v = tuple(pair[i] * pair[j] for i, j in sorted(marks))
            signature.append(columns.setdefault(v, len(columns)))
        return {
            (0, 0, 0, 0): "none",
            (0, 0, 1, 1): "source_0",
            (0, 1, 0, 1): "source_1",
            (0, 1, 1, 2): "unordered",
            (0, 1, 2, 3): "ordered",
        }[tuple(signature)]

    left = products(blocks.values())
    right = products([Counter(sources)])
    return [describe(m) for m in (left, right, left | right)]


@dataclass(frozen=True, repr=False)
class Design:
    """One common A-only projection, in first occurrence order in T then U."""

    training: list[int]
    labels: list[int]
    train_sources: list[int]
    observed: list[int]
    sources: list[int]
    parent: list[int]
    fine: list[float]
    coarse: list[float]

    def shape(self) -> tuple[list[int], int, int]:
        """Reconstruct grouping and both reservations independently."""
        t, n = len(self.training), len(self.observed)
        if not (
            2 <= t <= 512
            and 2 <= n <= 512
            and len(self.sources) == n
            and len(self.labels) == len(self.train_sources) == t
            and 1 <= len(self.coarse) <= len(self.parent) == len(self.fine) <= t + n
        ):
            raise ValueError("unbounded design")
        parents = Counter(self.parent[h] for h in self.observed)
        fine = Counter(self.observed)
        end = t + n + 1
        tags = []
        for h, s in zip(self.observed, self.sources, strict=True):
            p = self.parent[h]
            tags.append((p if parents[p] > 1 else end, h if fine[h] > 1 else end, s))
        index = {tag: j for j, tag in enumerate(sorted(set(tags)))}
        classes = Counter(p for p, _, _ in index if p != end)
        work = 128 * end**2 + 128 * (n + 1) ** 3
        space = 2097152 + 384 * (n + 1) ** 2 + 128 * end
        for p, v in classes.items():
            k = parents[p]
            work += 512 * (k + 1) ** 2 * (v + 1) ** 2
            space += 512 * (k + 1) * (v + 1) ** 2
        if work > 60_000_000_000 or space > 268435456:
            raise ValueError("marked quota")
        return [index[tag] for tag in tags], work, space

    def solve(self, cell: str, *, inspect_rates: bool = False) -> Exact:
        if cell not in CELLS or (inspect_rates and cell not in PRIORS["hierarchical"]):
            raise ValueError("unknown cell")
        return self._solve(cell, inspect_rates)

    def solve_at(self, rates: tuple[float, float]) -> Exact:
        """Evaluate the same nested law at explicit private source rates."""
        if (
            type(rates) is not tuple
            or len(rates) != 2
            or any(type(x) is not float or not 1e-8 <= x <= 1 - 1e-8 for x in rates)
        ):
            raise ValueError("invalid rates")
        return self._solve(list(rates), False)

    def _solve(self, cell: str | list[float], inspect_rates: bool) -> Exact:
        groups, work, space = self.shape()
        request = vars(self) | {
            "cell": cell,
            "selection": SPEC,
            "work": work,
            "bytes": space,
        }
        bridge = (
            licorne.general_nested_v2 if inspect_rates else licorne.general_nested_v1
        )
        if isinstance(cell, list):
            bridge = licorne.general_nested_v3
        raw = bridge(json.dumps(request, allow_nan=False))
        if type(raw) is not str or len(raw) > 32 << 20 or not raw.isascii():
            raise ValueError("oversized study")
        x = json.loads(raw)
        extra = {}
        origin = "private_nested_v3" if isinstance(cell, list) else "private_nested_v1"
        if inspect_rates:
            origin = "private_nested_v2"
            expected = source_design(self.labels, self.train_sources, self.sources)
            if (
                type(x) is not dict
                or x.pop("resolution", None) != expected
                or (len(self.fine) == 1 and self.fine[0] >= 1 - 1e-12)
            ):
                raise ValueError("unverified source resolution")
            extra["resolution"] = expected
        counts = Counter(groups)
        cells = [
            (i, j)
            for i, j in combinations_with_replacement(sorted(counts), 2)
            if i != j or counts[i] > 1
        ]
        if (
            type(x) is not dict
            or set(x)
            != {
                "origin",
                "cell",
                "publishable",
                "abstain",
                "groups",
                "tails",
                "training",
                "prediction",
                "work",
                "bytes",
                "dropped",
            }
            or x["origin"] != origin
            or x["publishable"] is not False
            or x["abstain"] is not True
            or x["cell"] != cell
            or (isinstance(cell, list) and any(type(k) is not float for k in x["cell"]))
            or x["groups"] != groups
            or any(type(i) is not int for i in x["groups"])
            or type(x["work"]) is not int
            or type(x["bytes"]) is not int
            or x["work"] != work
            or x["bytes"] != space
            or any(
                type(x[k]) is not float or not math.isfinite(x[k])
                for k in ("training", "prediction")
            )
            or type(x["dropped"]) is not list
            or len(x["dropped"]) != 3
            or any(type(i) is not int or i < 0 for i in x["dropped"])
            or type(x["tails"]) is not list
            or len(x["tails"]) != len(cells)
        ):
            raise ValueError("invalid study")
        table = {}
        for pair, (i, j, p, q) in zip(cells, x["tails"], strict=True):
            if (
                type(i) is not int
                or type(j) is not int
                or (i, j) != pair
                or type(p) is not float
                or type(q) is not float
                or not (0 < p <= 1 and 0 < q <= 1 and abs(p + q - 1) < 1e-10)
            ):
                raise ValueError("invalid tails")
            table[pair] = (p, q)
        return Exact(
            groups,
            table,
            {k: x[k] for k in ("work", "bytes", "training", "prediction", "dropped")}
            | {"group_count": len(counts), "group_pairs": len(table)}
            | extra,
        )


def combine(parts: dict[str, Exact], kind: str) -> Exact:
    """Normalize once after U, retaining the two tails in log coordinates."""
    prior = PRIORS[kind]
    models = [parts[k] for k in prior]
    first = models[0]
    keys = list(first.table)
    if any(v.groups != first.groups or list(v.table) != keys for v in models):
        raise ValueError("incompatible cells")
    log_t = np.asarray(
        [math.log(w) + parts[k].audit["training"] for k, w in prior.items()]
    )
    log_u = log_t + np.asarray([m.audit["prediction"] for m in models])
    rates = np.array([CELLS[k][:2] for k in prior])
    audit = {}

    def posterior(log, stage):
        z = float(logsumexp(log))
        shifted = log - z
        weights = np.exp(shifted)
        if not np.isfinite(shifted).all() or abs(weights.sum() - 1.0) >= 1e-10:
            raise ArithmeticError("cell update")
        audit[stage] = z
        audit[stage + "_moments"] = [
            (weights @ rates).tolist(),
            (weights @ (rates**2)).tolist(),
        ]
        audit[stage + "_moment_dropped"] = sum(
            int(
                np.count_nonzero(
                    (weights[:, None] > 0) & (weights[:, None] * (rates**power) == 0)
                )
            )
            for power in (1, 2)
        )
        audit[stage + "_logs"] = shifted.tolist()
        audit[stage + "_dropped"] = int(np.count_nonzero(weights == 0))
        return shifted

    posterior(log_t, "training")
    log_weights = posterior(log_u, "prediction")
    audit["prediction"] -= audit["training"]
    logs = (
        np.log(np.asarray([list(m.table.values()) for m in models]))
        + log_weights[:, None, None]
    )
    centered = logs - logs.max(axis=0)
    audit["tail_dropped"] = int(np.count_nonzero(np.exp(centered) == 0))
    values = np.exp(logsumexp(logs, axis=0))
    totals = values.sum(axis=1)
    if not (np.all(values > 0) and np.all(abs(totals - 1) < 1e-10)):
        raise ArithmeticError("lost tail")
    values = values / totals[:, None]
    return Exact(
        first.groups, dict(zip(keys, map(tuple, values.tolist()), strict=True)), audit
    )


def design(
    q: Dictionary,
    t: tuple[Row, ...],
    labels: list[int],
    u: tuple[Row, ...],
    depth: Depth,
) -> Design:
    if depth not in PROJECTIONS.values():
        raise ValueError("projection")
    fine = {}
    parent = {}

    def indices(rows):
        return [fine.setdefault(key(x, (3, 3)), len(fine)) for x in project(rows)]

    training = indices(t)
    observed = indices(u)
    mapping = [parent.setdefault(key(x, depth), len(parent)) for x in fine]
    return Design(
        training,
        labels,
        [r.source for r in t],
        observed,
        [r.source for r in u],
        mapping,
        [q.mass(x, (3, 3)) for x in fine],
        [q.mass(x, depth) for x in parent],
    )
