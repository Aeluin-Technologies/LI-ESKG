"""A second preregistered support study. Run only on a remote Linux worker."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import resource
from collections import Counter, defaultdict
from enum import Enum
from itertools import combinations
from math import comb
from time import perf_counter_ns

import licorne
import panel
import retrieval as baseline
from li_splink import Field, FuzzyCalibration, Record, Reference, Scope, predict_batch
from retrieval import Pair, Population, Row, Run


def check_contract() -> None:
    """Reject transitive leakage into the holdout and unstable width selection."""
    links = {(1, 2), (3, 4), (2, 3), (6, 7)}
    if unseen(set(range(1, 8)), {1}, links) != {5, 6, 7}:
        raise ValueError("connected publication leaked into the holdout")
    short = Row("abc", "", ())
    long = Row("x" * 32, "", ())
    empty = Row("", "", ())
    if (
        width((short, long, empty)) != 3
        or width((empty, long, long, short)) != 7
        or width((empty,)) != 3
    ):
        raise ValueError("unexpected document width")
    disjoint = (Row("abc" + "x" * 40, "", ()), Row("abc" + "y" * 40, "", ()))
    if any(set(a) & set(b) for a, b in combinations(documents(disjoint), 2)):
        raise ValueError("short fragments admitted against the long-title policy")
    if documents((short, empty, short)) != ((1,), (), (1,)):
        raise ValueError("short-name compatibility")


class FieldSchema(Enum):
    """Versioned schema for the explicit v3 profile."""

    NAME = "person-or-organization-name/v1"
    PUBLICATION_TITLE = "publication-title/v1"


def width(rows: tuple[Row, ...], schema: FieldSchema | None = None) -> int:
    """Select one width for every row using only the authorized feature panel."""
    if schema is FieldSchema.NAME:
        return 3
    if schema is FieldSchema.PUBLICATION_TITLE:
        return 7
    if schema is not None:
        raise ValueError("unknown field schema")
    nonempty = [len(r.name) for r in rows if r.name]
    return 7 if 2 * sum(n >= 32 for n in nonempty) > len(nonempty) else 3


def documents(
    rows: tuple[Row, ...], schema: FieldSchema | None = None
) -> baseline.Keys:
    """Use a fresh vocabulary and one fixed width per projection."""
    k = width(rows, schema)
    return baseline.encode(
        (row.name[i : i + k] for i in range(len(row.name) - k + 1)) for row in rows
    )


def unseen(roster: set[int], seen: set[int], links: set[Pair]) -> set[int]:
    """Gold closure is used exclusively to exclude seen publications."""
    neighbors: dict[int, set[int]] = defaultdict(set)
    if not seen <= roster:
        raise ValueError("foreign sample")
    for a, b in links:
        if a == b or a not in roster or b not in roster:
            raise ValueError("Cora annotation")
        neighbors[a].add(b)
        neighbors[b].add(a)
    pending = list(seen)
    remaining = roster - seen
    while pending:
        for citation in neighbors[pending.pop()]:
            if citation in remaining:
                remaining.remove(citation)
                pending.append(citation)
    return remaining


def cora_holdout() -> Population:
    """Exclude every Cora component touched by the original panel."""
    xml = baseline.cora_file(
        "CORA.xml", 646167, "d3e826c27967849d2f5bc59db4ad453c6b0805c5"
    )
    gold = baseline.cora_file(
        "cora_gold.csv", 547411, "c7774ac0ef8b26dc4fe68ab6129c1bc804637d93"
    )
    parts = re.split(r'<NEWREFERENCE\s+id="(\d+)">', xml.decode("latin1"))
    refs = dict(zip(map(int, parts[1::2]), parts[2::2], strict=True))
    if len(refs) != 1879 or len(parts) != 3759:
        raise ValueError("Cora roster")
    labels = csv.reader(io.StringIO(gold.decode("utf-8-sig")), delimiter=";")
    if next(labels) != ["id1", "id2"]:
        raise ValueError("Cora schema")
    links = {(int(a), int(b)) for a, b in labels}
    ordered = sorted(refs, key=lambda x: hashlib.sha256(str(x).encode()).digest())
    remaining = unseen(set(refs), set(ordered[:350]), links)
    selected = [k for k in ordered if k in remaining][:350]
    if not set(selected).isdisjoint(ordered[:350]) or any(
        (a in remaining) != (b in remaining) for a, b in links
    ):
        raise ValueError("holdout leakage")
    rows: list[Row] = []
    for key in selected:
        title = panel.normalize(
            " ".join(re.findall(r"<title>(.*?)</title>", refs[key], re.DOTALL))
        )
        authors = panel.normalize(
            " ".join(re.findall(r"<author>(.*?)</author>", refs[key], re.DOTALL))
        )
        rows.append(
            Row(title, "", tuple(word for word in authors.split() if len(word) >= 4))
        )
    if not any(r.name for r in rows) or not any(r.context for r in rows):
        raise ValueError("Cora fields")
    pos = {k: i for i, k in enumerate(selected)}
    truth = frozenset(
        (min(pos[a], pos[b]), max(pos[a], pos[b]))
        for a, b in links
        if a in pos and b in pos
    )
    return Population("cora-unseen", tuple(rows), truth)


def synthetic_holdout(*, seed: int = 91237) -> Population:
    """Generate an independent pair population with fresh names and collisions."""
    rng = random.Random(seed)
    words = ["".join(rng.choices("abcdefghijklmnop", k=6)) for _ in range(96)]
    records: list[tuple[int, Row]] = []
    for entity in range(180):
        x, y = rng.sample(words, k=2)
        locality, code = str(rng.randrange(24)), str(rng.randrange(48))
        for _ in range(2):
            name = f"{x} {y}" if rng.random() < 0.5 else f"{y} {x}"
            if rng.random() < 0.7:
                i = rng.randrange(len(name))
                name = name[:i] + name[i + 1 :]
            if rng.random() < 0.05:
                name = ""
            town = str(rng.randrange(24)) if rng.random() < 0.2 else locality
            records.append(
                (entity, Row(name, "" if rng.random() < 0.4 else code, (town,)))
            )
    rng.shuffle(records)
    truth = frozenset(
        (a, b)
        for a, b in combinations(range(len(records)), 2)
        if records[a][0] == records[b][0]
    )
    return Population(f"synthetic-{seed}", tuple(row for _, row in records), truth)


def profile_pin(name: str, rows: tuple[Row, ...], schema: FieldSchema | None) -> bytes:
    """Bind the policy version, semantic field type, width and population."""
    profile = "retrieval-v2" if schema is None else f"retrieval-v3/{schema.value}"
    return f"{profile}/{width(rows, schema)}/{name}/".encode()


def retrieve(
    name: str, rows: tuple[Row, ...], schema: FieldSchema | None = None
) -> Run:
    """Generate candidates without access to labels or identifiers."""
    start = perf_counter_ns()
    revisions = tuple(
        hashlib.sha256(json.dumps((r.name, r.code, r.context)).encode()).digest()
        for r in rows
    )
    profile = profile_pin(name, rows, schema)
    scope = Scope(hashlib.sha256(profile + b"".join(revisions)).digest(), 1, 1)
    records = tuple(Reference(i, 1, revision) for i, revision in enumerate(revisions))
    projection = tuple(
        Record(ref, row.name, row.code) for ref, row in zip(records, rows, strict=True)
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
        population=f"retrieval-only-{name}",
    )
    before = perf_counter_ns()
    result = predict_batch(scope, projection, model, lambda pin: pin == scope, chunks=2)
    splink_ns = perf_counter_ns() - before
    structured = tuple((p.left.id, p.right.id) for p in result.pairs)
    edges, costs = licorne.retrieval(
        scope.pin,
        revisions,
        structured,
        documents(rows, schema),
        baseline.encode(row.context for row in rows),
    )
    elapsed = perf_counter_ns() - start
    support = {(a, b): frozenset(ids) for a, b, ids in edges}
    if (
        len(support) != len(edges)
        or any(
            not 0 <= a < b < len(rows)
            or not ids
            or not ids <= baseline.STRATEGIES.keys()
            for (a, b), ids in support.items()
        )
        or {pair for pair, ids in support.items() if 11 in ids} != set(structured)
        or {k for k, _, _ in costs} != baseline.STRATEGIES.keys()
    ):
        raise ValueError("native attribution")
    return Run(
        support,
        {k: (work, ns) for k, work, ns in costs},
        result.rule_counts,
        splink_ns,
        elapsed,
    )


def summary(
    population: Population, schema: FieldSchema | None = None
) -> dict[str, object]:
    """Measure direct coverage and refusal thresholds on one fixed universe."""
    n = len(population.rows)
    truth = population.truth
    if not truth or any(not 0 <= a < b < n for a, b in truth):
        raise ValueError("missing or unaligned truth")
    total = comb(n, 2)
    run = retrieve(population.name, population.rows, schema)

    def measures(pairs: set[Pair]) -> dict[str, object]:
        degree = Counter(i for pair in pairs for i in pair)
        return {
            "candidates": len(pairs),
            "recall": len(truth.intersection(pairs)) / len(truth),
            "misses": len(truth.difference(pairs)),
            "reduction": (total - len(pairs)) / total,
            "mean_degree": 2 * len(pairs) / n,
            "isolates": n - len(degree),
            "p95_degree": sorted(degree[i] for i in range(n))[(95 * n - 1) // 100],
            "max_degree": max(degree.values(), default=0),
        }

    output: dict[str, object] = {
        "population": population.name,
        "rows": n,
        "positives": len(truth),
        "possible": total,
        "width": width(population.rows, schema),
        "union": measures(set(run.support)),
        "splink_first_rule_counts": run.counts,
        "splink_ns": run.splink_ns,
        "wall_ns": run.wall_ns,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "passed": 100 * len(truth.intersection(run.support)) >= 95 * len(truth)
        and 100 * (total - len(run.support)) >= 20 * total,
    }
    for key, name in baseline.STRATEGIES.items():
        pairs = {pair for pair, ids in run.support.items() if key in ids}
        unique = {pair for pair in pairs if len(run.support[pair]) == 1}
        work, ns = run.costs[key]
        output[name] = {
            **measures(pairs),
            "unique": len(unique),
            "unique_positives": len(truth.intersection(unique)),
            "native_work": work,
            "native_ns": ns,
        }
    return output


if __name__ == "__main__":
    baseline.check_binding()
    check_contract()
    for load in (
        baseline.synthetic,
        baseline.procurement,
        baseline.cora,
        synthetic_holdout,
        cora_holdout,
    ):
        print(json.dumps(summary(load()), sort_keys=True, allow_nan=False), flush=True)
