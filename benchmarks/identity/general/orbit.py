"""O1 bounds on exact marginal losses. Test labels never leave the evaluator."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from enum import Enum, auto
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from . import evaluation
from .literal import PANELS, prefixes
from .public import _legacy, structured
from .scale import limits, usage
from .sources import DATA, load_public
from .splits import closed_groups, split_by_component

SNAPSHOTS = Path("docs/general/supplements")
METRICS = ("brier", "log_loss")
type Pair = tuple[int, int]


class Marker(Enum):
    """Neither marker compares equal to a present string, including empty."""

    MISSING = auto()
    UNIQUE = auto()


class Floor(TypedDict):
    """Only pooled counts and optimistic loss bounds may leave this module."""

    cells: int
    mixed: int
    mixed_queries: int
    mixed_positives: int
    brier: float
    log_loss: float


def signatures(rows: list[list[str | None]], coarse: bool) -> list[int]:
    """Assign arbitrary row class numbers before considering the query frame."""
    if not 2 <= len(rows) <= 512 or any(
        len(row) != 2
        or any(x is not None and (not isinstance(x, str) or len(x) > 3) for x in row)
        for row in rows
    ):
        raise ValueError("invalid prefix roster")
    counts = Counter(
        (field, x) for row in rows for field, x in enumerate(row) if x is not None
    )

    def tag(field: int, x: str | None) -> str | Marker:
        if x is None:
            return Marker.MISSING
        if coarse and counts[field, x] == 1:
            return Marker.UNIQUE
        return x

    classes: dict[tuple[str | Marker, str | Marker], int] = {}
    return [classes.setdefault((tag(0, a), tag(1, b)), len(classes)) for a, b in rows]


def cell(ids: list[int], i: int, j: int) -> Pair:
    """Identify an unordered pair of signatures, allowing two equal tags."""
    return min(ids[i], ids[j]), max(ids[i], ids[j])


def floor(ids: list[int], queries: list[Pair], links: frozenset[Pair]) -> Floor:
    """Relax all between-cell consistency constraints on the scored frame."""
    n = len(queries)
    if not 2 <= len(ids) <= 512 or not 1 <= n <= 126756 or len(links) > n:
        raise ValueError("unbounded frame")
    totals: Counter[Pair] = Counter()
    positives: Counter[Pair] = Counter()
    previous = (-1, -1)
    for i, j in queries:
        if not 0 <= i < j < len(ids) or (i, j) <= previous:
            raise ValueError("invalid pair")
        previous = (i, j)
        key = cell(ids, i, j)
        totals[key] += 1
        if previous in links:
            positives[key] += 1
    if positives.total() != len(links):
        raise ValueError("unscored truth")
    mixed = [(h, totals[k] - h) for k, h in positives.items() if h < totals[k]]
    return {
        "cells": len(totals),
        "mixed": len(mixed),
        "mixed_queries": sum(h + t for h, t in mixed),
        "mixed_positives": sum(h for h, _ in mixed),
        "brier": math.fsum(h * t / (h + t) for h, t in mixed) / n,
        "log_loss": math.fsum(
            h * math.log1p(t / h) + t * math.log1p(h / t) for h, t in mixed
        )
        / n,
    }


def exceeds(bound: float, control: float, margin: float) -> str:
    """An exclusion applies only to the point score on the observed test frame."""
    if not all(math.isfinite(x) and x >= 0 for x in (control, bound)) or margin not in (
        0.02,
        0.05,
    ):
        raise ValueError("invalid margin")
    gap = bound - (1 + margin) * control
    if abs(gap) <= 1e-10:
        return "boundary"
    return "excluded" if gap > 0 else "not_excluded"


def evaluate(key: str) -> dict:
    """Reconstruct and check a frozen control before reporting either floor."""
    if key not in PANELS:
        raise ValueError("unregistered frame")
    label = "literal_" + key.replace("-", "_")
    pin = json.loads((SNAPSHOTS / "manifest.json").read_text())["1ce6680"]["sha256"][
        label
    ]
    raw = (SNAPSHOTS / (label + ".jsonl")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("changed reference")
    frozen = json.loads(raw)
    if key in DATA:
        train, test = split_by_component(load_public(key))
    else:
        train, test, _ = _legacy(key)
    if (
        frozen["protocol"] != "L1"
        or frozen["dataset"] != key
        or not 2 <= len(test.records) == frozen["roster"] <= 512
        or not 2 <= len(train.records) == frozen["training"] <= 512
        or test.universe != frozen["universe"]
        or train.splits
        or test.splits
        or test.universe not in ("all_pairs", "cross_source")
    ):
        raise ValueError("changed roster")
    rows = prefixes(test.records)
    exact, coarse = signatures(rows, False), signatures(rows, True)
    queries = test.pairs()
    control = frozen["scores"]["splink"]
    if (
        not 0
        < len(test.annotation)
        == control["positive"]
        < len(queries)
        == control["n"]
        <= 126756
        or len(set(closed_groups(test))) != frozen["units"]
        or queries
        != [
            (i, j)
            for i, j in combinations(range(len(rows)), 2)
            if test.universe == "all_pairs"
            or test.records[i].source != test.records[j].source
        ]
    ):
        raise ValueError("incomplete frame")
    closed_groups(train)
    base = (len(train.annotation) + 1) / (len(train.pairs()) + 2)
    p, q = structured(train, test.records, queries, base)
    check = evaluation.scores([pair in test.annotation for pair in queries], p, q)
    if not all(
        isinstance(check[k], float) and abs(check[k] - control[k]) < 1e-10
        for k in METRICS
    ):
        raise ValueError("control mismatch")
    literal = floor(exact, queries, test.annotation)
    bound = floor(coarse, queries, test.annotation)
    if bound["cells"] > literal["cells"] or any(
        literal[k] - bound[k] >= 1e-10 for k in METRICS
    ):
        raise ValueError("invalid nesting")
    return {
        "dataset": key,
        "queries": len(queries),
        "positive": len(test.annotation),
        "splink": {k: control[k] for k in METRICS},
        "literal": literal,
        "singletons": bound,
        "point_criteria": {
            str(m): {k: exceeds(bound[k], control[k], m) for k in METRICS}
            for m in (0.02, 0.05)
        },
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private O1 worker failed", file=sys.stderr)
    start = perf_counter()
    reports = [evaluate(name) for name in PANELS]
    print(
        json.dumps(
            {
                "protocol": "O1",
                "frames": reports,
                "abstain": True,
                "publication": False,
                "eligible": False,
                "usage": usage(),
                "worker": limits(),
                "seconds": perf_counter() - start,
            },
            allow_nan=False,
        )
    )
