"""Measure full-panel co-reference under one ordered law on a Linux worker."""

import json
import math
import resource
from collections import Counter
from collections.abc import Iterator
from hashlib import sha256
from itertools import combinations
from time import perf_counter_ns

import licorne
from cohorts import words
from li_splink import Field, FuzzyCalibration, Record, Reference, Scope
from li_splink.union import predict_panel
from metrics import quality, reference
from retrieval import Pair, Population, Row, procurement, synthetic
from retrieval_v2 import FieldSchema, retrieve, synthetic_holdout
from retrieval_v3 import restaurant

type Bin = tuple[int, int, int]
type Bins = dict[Pair, Bin]
ABSENT: Bin = (-1, -1, -1)


def check() -> None:
    for bad in ((), ((1.0,),), ((), (math.nan,)), ((), (0.0,))):
        try:
            licorne.ordered_panel(bad)
        except ValueError:
            continue
        raise ValueError("unbounded input")
    labels, mass, values = licorne.ordered_panel(((), (2.0,), (3.0, 4.0)))
    if (
        labels != [0, 0, 0]
        or not math.isclose(math.exp(mass), 14 / 24)
        or len(values) != 3
    ):
        raise ValueError("joint law mismatch")


def features(name: str, rows: tuple[Row, ...]) -> Bins:
    """Extract joint comparison levels. No gold labels enter either pass."""
    run = retrieve(name, rows, FieldSchema.NAME)
    pairs = tuple(sorted(run.support))
    records = tuple(
        Record(
            Reference(
                i, 1, sha256(json.dumps((r.name, r.code, r.context)).encode()).digest()
            ),
            r.name,
            r.code,
        )
        for i, r in enumerate(rows)
    )
    scope = Scope(
        sha256(
            b"ordered/v1/"
            + name.encode()
            + b"".join(r.observation.content_hash for r in records)
            + json.dumps(pairs).encode()
        ).digest(),
        1,
        1,
    )
    model = FuzzyCalibration(
        11,
        12,
        13,
        0.01,
        Field(0.7, 0.01),
        Field(0.8, 0.05),
        True,
        name_near=Field(0.2, 0.03),
        population=name,
    )
    result = predict_panel(scope, records, model, lambda pin: pin == scope, pairs)
    if pairs != tuple((p.left.id, p.right.id) for p in result.pairs):
        raise ValueError("missing candidate")
    fragments = [
        {r.name[i : i + 3] for i in range(len(r.name) - 2)} for r in map(words, rows)
    ]
    bins: Bins = {}
    for pair, p in zip(pairs, result.pairs, strict=True):
        i, j = pair
        a, b = fragments[i], fragments[j]
        overlap = 2 * len(a & b) / max(1, len(a) + len(b))
        same = len(set(rows[i].context).intersection(rows[j].context))
        shared_code = bool(rows[i].code and rows[i].code == rows[j].code)
        evidence = p.weight - math.log2(model.prior / (1 - model.prior))
        bins[pair] = (
            int(evidence >= 0) + int(evidence >= 3),
            int(overlap >= 0.40) + int(overlap >= 0.75),
            min(2, same + shared_code),
        )
    return bins


def calibrate(train: Population) -> dict[Bin, float]:
    """Estimate a single joint table and one separate omitted-pair level."""
    bins = features(train.name, train.rows)
    count: Counter[Bin] = Counter()
    hits: Counter[Bin] = Counter()
    prior = len(train.truth) / math.comb(len(train.rows), 2)
    if not 0 < prior < 1:
        raise ValueError("empty calibration support")
    for pair in combinations(range(len(train.rows)), 2):
        key = bins.get(pair, ABSENT)
        count[key] += 1
        hits[key] += int(pair in train.truth)
    return {
        key: (hits[key] + 2 * prior) / (count[key] - hits[key] + 2 * (1 - prior))
        for key in count
    }


def study(train: Population, test: Population) -> dict[str, object]:
    """Retain every pair including those unselected at retrieval."""
    started = perf_counter_ns()
    odds = calibrate(train)
    prior = len(train.truth) / math.comb(len(train.rows), 2)
    unseen = prior / (1 - prior)
    fitted = perf_counter_ns()
    bins = features(test.name, test.rows)
    n = len(test.rows)
    matrix = tuple(
        tuple(odds.get(bins.get((i, j), ABSENT), unseen) for i in range(j))
        for j in range(n)
    )
    solving = perf_counter_ns()
    labels, log_mass, pairs = licorne.ordered_panel(matrix)
    done = perf_counter_ns()
    size = math.comb(n, 2)
    if len(labels) != n or len(pairs) != size or log_mass > 0:
        raise ValueError("incomplete law")
    squared = loss = 0.0
    levels = (0.5, 0.8, 0.95, 0.99)
    covered: Counter[float] = Counter()
    errors: Counter[float] = Counter()
    accepted: Counter[float] = Counter()
    false_links: Counter[float] = Counter()
    for k, (i, j, p) in enumerate(pairs):
        if not (0 <= i < j < n and k == j * (j - 1) // 2 + i and 0 < p < 1):
            raise ValueError("incomplete support")
        same = (i, j) in test.truth
        joined = labels[i] == labels[j]
        squared += (p - same) ** 2
        loss -= math.log(p) if same else math.log1p(-p)
        for level in levels:
            if (p if joined else 1 - p) >= level:
                covered[level] += 1
                errors[level] += int(same != joined)
                accepted[level] += int(joined)
                false_links[level] += int(joined and not same)
    return {
        "population": test.name,
        "training": train.name,
        "training_size": len(train.rows),
        "training_positive": len(train.truth),
        "observations": n,
        "positives": len(test.truth),
        "direct": len(test.truth.intersection(bins)),
        "candidates": len(bins),
        "probabilities": len(pairs),
        "greedy_log_mass": log_mass,
        "brier": squared / size,
        "logloss": loss / size,
        "risk_coverage": [
            (
                t,
                covered[t] / size,
                errors[t] / covered[t] if covered[t] else None,
                accepted[t],
                false_links[t] / accepted[t] if accepted[t] else None,
            )
            for t in levels
        ],
        "fit_ms": (fitted - started) / 1e6,
        "predict_ms": (done - fitted) / 1e6,
        "solver_ms": (done - solving) / 1e6,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **quality(reference(n, test.truth), labels),
    }


def panels() -> Iterator[tuple[Population, Population]]:
    """One development population per test panel. No model selection."""
    yield synthetic(seed=21419), synthetic()
    yield procurement(development=True), procurement()
    yield restaurant(development=True), restaurant()
    yield synthetic_holdout(seed=129893), synthetic_holdout(seed=513073)


if __name__ == "__main__":
    check()
    for train, test in panels():
        output = study(train, test)
        print(json.dumps(output, sort_keys=True, allow_nan=False), flush=True)
