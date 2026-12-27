"""K1 dictionary projections and checked private inference. No held-out labels."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement

import licorne
import numpy as np

from .public import SPEC
from .sources import Row

type Literal = tuple[str | None, str | None]
type Depth = tuple[int, int]

DEPTHS = ((1, 1), (3, 0), (0, 3), (3, 3), (6, 6))
RATES = ("fixed", "integrated")


def key(x: Literal, depth: Depth) -> Literal:
    """Marginalize the mask if and only if a field is ignored."""
    a, b = x
    left, r = depth
    return (
        None if not left or a is None else a[:left],
        None if not r or b is None else b[:r],
    )


def project(rows: tuple[Row, ...]) -> list[Literal]:
    if not 2 <= len(rows) <= 512:
        raise ValueError("unbounded input")
    for row in rows:
        for x in row.text:
            if x is not None and (
                type(x) is not str
                or len(x) > 65536
                or any(0xD800 <= ord(s) <= 0xDFFF for s in x)
            ):
                raise ValueError("invalid scalar sequence")
    return [key(row.text, (6, 6)) for row in rows]


class Field:
    """Smoothed stop-symbol distribution conditional on field presence."""

    def __init__(self, values: list[str | None]):
        present = [x for x in values if x is not None]
        self.absent = (len(values) - len(present) + 1) / (len(values) + 2)
        self.counts = [
            Counter(x[i : i + 1] for x in present if len(x) >= i) for i in range(6)
        ]
        self.denoms = [c.total() + 1 for c in self.counts]

    def mass(self, x: str | None, d: int) -> float:
        if d == 0:
            return 1.0
        if x is None:
            return self.absent
        return (1 - self.absent) * math.prod(
            (self.counts[i][x[i : i + 1]] + 1 / 1112065) / self.denoms[i]
            for i in range(min(d, len(x) + 1))
        )


class Dictionary:
    """Positive joint background on two optional six-scalar sequences."""

    def __init__(self, rows: tuple[Row, ...]):
        self.entries = project(rows)
        self.counts = {d: Counter(key(x, d) for x in self.entries) for d in DEPTHS}
        self.fields = tuple(Field(list(v)) for v in zip(*self.entries, strict=True))

    def mass(self, x: Literal, d: Depth) -> float:
        surface = key(x, d)
        empirical = self.counts[d][surface] / len(self.entries)
        independent = math.prod(
            f.mass(y, k) for f, y, k in zip(self.fields, surface, d, strict=True)
        )
        return 0.5 * (empirical + independent)

    def complete(self, rows: list[Literal]) -> float:
        return math.fsum(math.log(self.mass(x, (6, 6))) for x in rows)


@dataclass(frozen=True, repr=False)
class Exact:
    """Confidential row-group mapping and a table over exchangeability classes."""

    groups: list[int]
    table: dict[tuple[int, int], tuple[float, float]]
    audit: dict

    def pairs(self, queries: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        if not 0 < len(queries) <= 130816 or any(
            not 0 <= i < j < len(self.groups) for i, j in queries
        ):
            raise ValueError("invalid query scope")
        values = np.asarray(
            [
                self.table[tuple(sorted((self.groups[i], self.groups[j])))]
                for i, j in queries
            ]
        )
        return values[:, 0], values[:, 1]


def solve(
    training: list[int],
    labels: list[int],
    observed: list[int],
    masses: list[float],
    rate: str,
) -> Exact:
    """Check all output dimensions and the reservation before using an estimate."""
    n, t = len(observed), len(training)
    if (
        rate not in RATES
        or not 2 <= n <= 512
        or not 2 <= t <= 512
        or len(labels) != t
        or not 1 <= len(masses) <= t + n
    ):
        raise ValueError("invalid key study")
    work = 64 * ((t + n + 1) ** 2 + (n + 1) ** 3)
    space = 1048576 + 512 * (n + 1) ** 2 + 128 * (t + n + 1)
    payload = {
        "selection": SPEC,
        "training": training,
        "labels": labels,
        "observed": observed,
        "masses": masses,
        "rate": rate,
        "work": work,
        "bytes": space,
    }
    raw = licorne.general_key_v1(json.dumps(payload, allow_nan=False))
    result = json.loads(raw)
    counts = Counter(observed)
    ids = {h: j for j, h in enumerate(sorted(k for k, c in counts.items() if c > 1))}
    groups = [ids.get(k, len(ids)) for k in observed]
    multiplicity = Counter(groups)
    cells = [
        (i, j)
        for i, j in combinations_with_replacement(sorted(multiplicity), 2)
        if i != j or multiplicity[i] > 1
    ]
    if (
        set(result)
        != {
            "origin",
            "publishable",
            "abstain",
            "groups",
            "tails",
            "bytes",
            "work",
            "training",
            "prediction",
            "dropped",
        }
        or result["origin"] != "private_key_v1"
        or any(type(i) is not int for i in result["groups"])
        or type(result["work"]) is not int
        or type(result["bytes"]) is not int
        or result["publishable"] is not False
        or result["abstain"] is not True
        or result["groups"] != groups
        or result["bytes"] != space
        or result["work"] != work
        or len(result["tails"]) != len(cells)
        or len(result["dropped"]) != 3
        or any(type(c) is not int or c < 0 for c in result["dropped"])
    ):
        raise ValueError("invalid private estimate")
    for name in ("training", "prediction"):
        log, mean, second = result[name]
        if (
            any(type(x) is not float for x in (log, mean, second))
            or not math.isfinite(log)
            or not 0 < mean < 1
            or not mean * mean - 1e-12 <= second <= mean
            or (rate == "fixed" and (mean, second) != (0.5, 0.25))
        ):
            raise ValueError("invalid moments")
    table = {}
    for pair, (a, b, p, q) in zip(cells, result["tails"], strict=True):
        if (
            type(a) is not int
            or type(b) is not int
            or type(p) is not float
            or type(q) is not float
            or (a, b) != pair
            or not (0 < p <= 1 and 0 < q <= 1 and abs(p + q - 1) < 1e-10)
        ):
            raise ValueError("invalid pair estimate")
        table[pair] = (p, q)
    return Exact(
        groups,
        table,
        {k: result[k] for k in ("training", "prediction", "work", "bytes", "dropped")}
        | {"group_count": len(multiplicity), "group_pairs": len(cells)},
    )


def fit(
    dictionary: Dictionary,
    training: list[Literal],
    labels: list[int],
    observed: list[Literal],
    depth: Depth,
    rate: str,
) -> Exact:
    """Use one first-occurrence index and one mass for a key shared between populations."""
    if depth not in DEPTHS:
        raise ValueError("unknown projection")
    ids = {}

    def compact(rows):
        return [ids.setdefault(k, len(ids)) for k in (key(x, depth) for x in rows)]

    t = compact(training)
    u = compact(observed)
    exact = solve(t, labels, u, [dictionary.mass(x, depth) for x in ids], rate)
    audit = exact.audit | {
        "log_training": dictionary.complete(training) + exact.audit["training"][0],
        "log_predictive": dictionary.complete(observed) + exact.audit["prediction"][0],
    }
    return Exact(exact.groups, exact.table, audit)
