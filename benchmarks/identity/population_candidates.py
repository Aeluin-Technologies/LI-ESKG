"""Full public projections only. No private authorization or publication port.

The five Splink keys are never frequency-filtered. Document and contextual
references occurring in more than 64 rows cannot nominate edges. Missing edges
remain available to the global partition model.
"""

import json
import math
import resource
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
from time import perf_counter_ns

import licorne
from cohorts import words
from li_splink import Field, FuzzyCalibration, Record, Reference, Scope
from li_splink.adapter import project
from li_splink.fuzzy import RULES, keys
from li_splink.union import predict_panel
from ordered import Bins, panels
from retrieval import Pair, Row, encode
from retrieval_v2 import FieldSchema, documents

PROFILE = "population-index/v1;structured-11-12-13;document-21-v2-q3;context-31-v2;df64;ordered-bins/v1"
CHANNELS = {11: "splink", 21: "document", 31: "context"}


@dataclass(frozen=True, slots=True, repr=False)
class Graph:
    """One raw score per selected edge. Support records every witness strategy."""

    name: str
    n: int
    bins: Bins
    support: dict[Pair, frozenset[str]]
    raw: dict[Pair, float]
    pin: str
    stats: dict[str, object]


def _digest(value: object) -> bytes:
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).digest()


def _structured(records: tuple[Record, ...]) -> dict[Pair, set[str]]:
    """Expand the existing Splink keys once and retain overlapping witnesses."""
    _, fields, _ = project(records, limit=512)
    blocks: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, values in enumerate(fields):
        for label, key in zip(RULES, keys(values), strict=True):
            if key is not None:
                blocks[label, key].append(i)
    if sum(math.comb(len(ids), 2) for ids in blocks.values()) > len(RULES) * 65_536:
        raise ValueError("structured posting budget")
    support: dict[Pair, set[str]] = defaultdict(set)
    for (label, _), ids in blocks.items():
        for pair in combinations(ids, 2):
            support[pair].add(label)
            if len(support) > 65_536:
                raise ValueError("pair budget")
    return dict(support)


def extract(name: str, rows: tuple[Row, ...]) -> Graph:
    """Freeze a projected public roster before retrieval. No gold fields enter."""
    started = perf_counter_ns()
    if not 2 <= len(rows) <= 512 or any(
        len(r.context) > 512
        or any(not k or len(k) > 512 for k in r.context)
        or len(r.name) > 512
        or len(r.code) > 512
        for r in rows
    ):
        raise ValueError("projection budget")
    revisions = tuple(_digest((r.name, r.code, r.context)) for r in rows)
    records = tuple(
        Record(Reference(i, 1, revision), r.name, r.code)
        for i, (r, revision) in enumerate(zip(rows, revisions, strict=True))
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
    projection = _digest([PROFILE, asdict(model), [r.hex() for r in revisions]])
    structured = _structured(records)
    edges, costs = licorne.indexed_retrieval(
        projection,
        revisions,
        tuple(sorted(structured)),
        documents(rows, FieldSchema.NAME),
        encode(r.context for r in rows),
    )
    support: dict[Pair, frozenset[str]] = {}
    for i, j, ids in edges:
        if (
            not 0 <= i < j < len(rows)
            or not ids
            or ((11 in ids) != ((i, j) in structured))
        ):
            raise ValueError("attribution")
        support[i, j] = frozenset(CHANNELS[k] for k in ids).union(
            structured.get((i, j), set())
        )
    if (
        len(edges) != len(support)
        or not structured.keys() <= support.keys()
        or len(edges) > 65_536
        or {k for k, _, _ in costs} != CHANNELS.keys()
    ):
        raise ValueError("incomplete graph")
    retrieved = perf_counter_ns()
    pairs = tuple(sorted(support))
    scope = Scope(
        _digest([projection.hex(), [(i, j, sorted(support[i, j])) for i, j in pairs]]),
        1,
        1,
    )
    result = predict_panel(scope, records, model, lambda pin: pin == scope, pairs)
    if pairs != tuple((p.left.id, p.right.id) for p in result.pairs):
        raise ValueError("scoring coverage")
    scored = perf_counter_ns()
    raw = {edge: p.weight for edge, p in zip(pairs, result.pairs, strict=True)}
    bins: Bins = {}
    fragments = [
        {r.name[i : i + 3] for i in range(len(r.name) - 2)} for r in map(words, rows)
    ]
    for (i, j), weight in raw.items():
        a, b = fragments[i], fragments[j]
        overlap = 2 * len(a & b) / max(1, len(a) + len(b))
        same = len(set(rows[i].context).intersection(rows[j].context))
        shared_code = bool(rows[i].code and rows[i].code == rows[j].code)
        evidence = weight - math.log2(model.prior / (1 - model.prior))
        bins[i, j] = (
            int(evidence >= 0) + int(evidence >= 3),
            int(overlap >= 0.40) + int(overlap >= 0.75),
            min(2, same + shared_code),
        )
    pin = _digest(
        [
            scope.pin.hex(),
            result.engine,
            result.profile,
            [(i, j, w, bins[i, j]) for (i, j), w in raw.items()],
        ]
    ).hex()
    return Graph(
        name,
        len(rows),
        bins,
        support,
        raw,
        pin,
        {
            "engine": result.engine,
            "scoring": result.profile,
            "profile": PROFILE,
            "work": {CHANNELS[k]: work for k, work, _ in costs},
            "native_ns": {CHANNELS[k]: ns for k, _, ns in costs},
            "retrieval_ns": retrieved - started,
            "score_stage_ns": scored - retrieved,
            "wall_ns": perf_counter_ns() - started,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


def report(graph: Graph, truth: frozenset[Pair]) -> dict[str, object]:
    """Evaluate direct pairs. A strategy ablation removes only its unique edges."""
    if not truth or any(not 0 <= i < j < graph.n for i, j in truth):
        raise ValueError("unaligned truth")
    total = math.comb(graph.n, 2)

    def metrics(pairs: set[Pair]) -> dict[str, object]:
        degrees = Counter(i for pair in pairs for i in pair)
        counts = sorted(degrees[i] for i in range(graph.n))
        return {
            "candidates": len(pairs),
            "recall": len(truth & pairs) / len(truth),
            "misses": len(truth - pairs),
            "reduction": 1 - len(pairs) / total,
            "mean_degree": 2 * len(pairs) / graph.n,
            "p95_degree": counts[math.ceil(0.95 * graph.n) - 1],
            "max_degree": counts[-1],
            "isolates": counts.count(0),
        }

    strategies: dict[str, object] = {}
    for strategy in (*CHANNELS.values(), *RULES):
        selected = {edge for edge, tags in graph.support.items() if strategy in tags}
        removed = {strategy}
        if strategy == "splink":
            removed.update(RULES)
        elif strategy in RULES:
            removed.add("splink")
        unique = {edge for edge in selected if graph.support[edge] <= removed}
        strategies[strategy] = {
            **metrics(selected),
            "unique": len(unique),
            "unique_positives": len(unique & truth),
            "recall_delta": len(unique & truth) / len(truth),
        }
    return {
        "panel": graph.name,
        "pin": graph.pin,
        "n": graph.n,
        "possible": total,
        "positive": len(truth),
        "union": metrics(set(graph.support)),
        "strategies": strategies,
        **graph.stats,
    }


def main() -> None:
    """Gate the same validation panels used for statistical comparison."""
    failed = []
    for _, test in panels():
        graph = extract(test.name, test.rows)
        print(
            json.dumps(report(graph, test.truth), sort_keys=True, allow_nan=False),
            flush=True,
        )
        if len(test.truth & graph.support.keys()) < 0.95 * len(test.truth) or len(
            graph.support
        ) > 0.8 * math.comb(graph.n, 2):
            failed.append(test.name)
        if test.name in {"sn", "restaurant"} and (
            not test.truth <= graph.support.keys()
            or len(graph.support) >= {"sn": 41742, "restaurant": 30404}[test.name]
        ):
            failed.append(test.name)
    if failed:
        raise ValueError("retrieval regression", failed)


if __name__ == "__main__":
    main()
