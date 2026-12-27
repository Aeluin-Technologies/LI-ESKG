"""Paired candidate support study. Run only on a remote Linux worker."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import resource
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from http.client import HTTPSConnection
from itertools import combinations
from math import comb
from pathlib import Path
from time import perf_counter_ns

import licorne
import panel
from li_splink import Field, FuzzyCalibration, Record, Reference, Scope, predict_batch

type Pair = tuple[int, int]
type Keys = tuple[tuple[int, ...], ...]
STRATEGIES = {11: "splink", 21: "document", 31: "context"}
CORA = "/cleanzr/cora/70e32d5d2e947407015de334a99bfaf35138d3ed/data-raw/"
SN = "/records/15888942/files/entity_linking_tabular_benchmark.zip"


def check_binding() -> None:
    """Reject malformed scopes, repeated offers, bad dimensions and hidden closure."""
    pin, revisions = b"P" * 32, (b"X" * 32, b"Y" * 32, b"Z" * 32)
    blank = ((), (), ())
    for scope, pairs, rows in (
        (bytes(32), (), blank),
        (pin, ((0, 1), (1, 0)), blank),
        (pin, ((0, 3),), blank),
        (pin, (), ((), ())),
        (pin, (), ((), (1, 1), ())),
    ):
        try:
            licorne.retrieval(scope, revisions, pairs, rows, blank)
        except ValueError:
            continue
        raise ValueError("invalid input accepted")
    edges, costs = licorne.retrieval(
        pin, revisions, ((1, 0),), ((1,), (1,), ()), ((), (2,), (2,))
    )
    if edges != [(0, 1, [11, 21]), (1, 2, [31])] or len(costs) != 3:
        raise ValueError("direct support or provider attribution")


@dataclass(frozen=True, slots=True, repr=False)
class Row:
    """Normalized retrieval features without identity labels."""

    name: str
    code: str
    context: tuple[str, ...]


@dataclass(frozen=True, slots=True, repr=False)
class Population:
    """Only this evaluator owns the pair labels."""

    name: str
    rows: tuple[Row, ...]
    truth: frozenset[Pair]


def download(host: str, path: str, maximum: int) -> bytes:
    """Read a bounded public object without cookies, credentials or redirects."""
    connection = HTTPSConnection(host, timeout=45)
    try:
        connection.request("GET", path, headers={"User-Agent": "LI-ESKG-retrieval/1"})
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"{host} {response.status}")
        data = response.read(maximum + 1)
        if len(data) > maximum:
            raise ValueError("archive exceeds cap")
        return data
    finally:
        connection.close()


def procurement(*, development: bool = False) -> Population:
    """Require the historical evaluator to reproduce the original holdout."""
    try:
        raw = download("zenodo.org", SN + "?download=1", 2_000_000)
    except OSError:
        raw = download("zenodo.org", "/api" + SN + "/content", 2_000_000)
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "sn.zip"
        source.write_bytes(raw)
        buyers = panel.buyers(source)
    train = {r.entity for block in panel.group(buyers, True) for r in block}
    test = [r for block in panel.group(buyers, False) for r in block]
    truth = frozenset(
        (i, j)
        for i, j in combinations(range(len(test)), 2)
        if test[i].entity == test[j].entity
    )
    if (
        len(test) != 504
        or not train.isdisjoint(r.entity for r in test)
        or len(truth) != 88
        or sum(i // 3 == j // 3 for i, j in truth) != 33
    ):
        raise ValueError("historical support mismatch")
    if development:
        test = [r for block in panel.group(buyers, True) for r in block]
        truth = frozenset(
            (i, j)
            for i, j in combinations(range(len(test)), 2)
            if test[i].entity == test[j].entity
        )
    rows = tuple(
        Row(
            r.name,
            r.address[2],
            tuple(f"{k}:{v}" for k, v in enumerate(r.address[:2]) if v),
        )
        for r in test
    )
    return Population("sn-dev" if development else "sn", rows, truth)


def cora_file(name: str, length: int, oid: str) -> bytes:
    """Check the pinned Git object and exact size before reading any fields."""
    data = download("raw.githubusercontent.com", CORA + name, length)
    blob = f"blob {length}\0".encode() + data
    if (
        len(data) != length
        or hashlib.sha1(blob, usedforsecurity=False).hexdigest() != oid
    ):
        raise ValueError("Cora object mismatch")
    return data


def cora() -> Population:
    """Select a deterministic sample without consulting gold links."""
    xml = cora_file("CORA.xml", 646167, "d3e826c27967849d2f5bc59db4ad453c6b0805c5")
    gold = cora_file(
        "cora_gold.csv", 547411, "c7774ac0ef8b26dc4fe68ab6129c1bc804637d93"
    )
    parts = re.split(r'<NEWREFERENCE\s+id="(\d+)">', xml.decode("latin1"))
    refs = dict(zip(map(int, parts[1::2]), parts[2::2], strict=True))
    if len(refs) != 1879 or len(parts) != 3759:
        raise ValueError("Cora roster")
    sample = sorted(refs, key=lambda x: hashlib.sha256(str(x).encode()).digest())[:350]
    pos = {k: i for i, k in enumerate(sample)}
    rows: list[Row] = []
    for key in sample:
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
    labels = csv.reader(io.StringIO(gold.decode("utf-8-sig")), delimiter=";")
    if next(labels) != ["id1", "id2"]:
        raise ValueError("Cora schema")
    truth: set[Pair] = set()
    for left, right in labels:
        a, b = int(left), int(right)
        if a == b or a not in refs or b not in refs:
            raise ValueError("Cora annotation")
        if a in pos and b in pos:
            i, j = pos[a], pos[b]
            truth.add((min(i, j), max(i, j)))
    return Population("cora", tuple(rows), frozenset(truth))


def synthetic(*, seed: int = 71017) -> Population:
    """Three noisy records per independent entity with missing identifiers."""
    rng = random.Random(seed)
    words = ["".join(rng.choices("abcdefghijklmnop", k=6)) for _ in range(90)]
    records: list[tuple[int, Row]] = []
    for entity in range(120):
        left, right = rng.sample(words, k=2)
        locality = str(rng.randrange(18))
        code = str(rng.randrange(45))
        for _ in range(3):
            name = f"{left} {right}"
            if rng.random() < 0.6:
                name = f"{right} {left}"
            if rng.random() < 0.75:
                i = rng.randrange(len(name))
                name = name[:i] + name[i + 1 :]
            if rng.random() < 0.08:
                name = ""
            town = locality if rng.random() < 0.8 else str(rng.randrange(18))
            records.append(
                (entity, Row(name, code if rng.random() < 0.6 else "", (town,)))
            )
    rng.shuffle(records)
    truth = frozenset(
        (a, b)
        for a, b in combinations(range(len(records)), 2)
        if records[a][0] == records[b][0]
    )
    name = "synthetic" if seed == 71017 else f"triples-{seed}"
    return Population(name, tuple(row for _, row in records), truth)


def encode(sets: Iterable[Iterable[str]]) -> Keys:
    """Use a fresh injective vocabulary per channel and projection."""
    vocab: dict[str, int] = {}
    return tuple(
        tuple(sorted({vocab.setdefault(token, len(vocab) + 1) for token in terms}))
        for terms in sets
    )


@dataclass(frozen=True, slots=True, repr=False)
class Run:
    """Retrieval artifacts, collected before any lookup of positive labels."""

    support: dict[Pair, frozenset[int]]
    costs: dict[int, tuple[int, int]]
    counts: tuple[int, ...]
    splink_ns: int
    wall_ns: int


def retrieve(name: str, rows: tuple[Row, ...]) -> Run:
    """Exercise all five real Splink passes and the same native candidate union."""
    start = perf_counter_ns()
    revisions = tuple(
        hashlib.sha256(json.dumps((r.name, r.code, r.context)).encode()).digest()
        for r in rows
    )
    scope = Scope(
        hashlib.sha256(b"retrieval-v1/" + name.encode() + b"".join(revisions)).digest(),
        1,
        1,
    )
    records = tuple(
        Record(Reference(i, 1, revision), row.name, row.code)
        for i, (row, revision) in enumerate(zip(rows, revisions, strict=True))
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
    result = predict_batch(scope, records, model, lambda pin: pin == scope, chunks=2)
    splink_ns = perf_counter_ns() - before
    structured = tuple((p.left.id, p.right.id) for p in result.pairs)
    documents = encode(
        (row.name[i : i + 3] for i in range(len(row.name) - 2)) for row in rows
    )
    contexts = encode(row.context for row in rows)
    edges, costs = licorne.retrieval(
        scope.pin, revisions, structured, documents, contexts
    )
    elapsed = perf_counter_ns() - start
    support = {(a, b): frozenset(ids) for a, b, ids in edges}
    if (
        len(support) != len(edges)
        or any(
            not 0 <= a < b < len(rows) or not ids or not ids <= STRATEGIES.keys()
            for (a, b), ids in support.items()
        )
        or {pair for pair, ids in support.items() if 11 in ids} != set(structured)
        or {k for k, _, _ in costs} != STRATEGIES.keys()
    ):
        raise ValueError("native attribution")
    return Run(
        support,
        {k: (work, ns) for k, work, ns in costs},
        result.rule_counts,
        splink_ns,
        elapsed,
    )


def summary(population: Population) -> dict[str, object]:
    """Evaluate every strategy and its unique contribution on exactly one roster."""
    run = retrieve(population.name, population.rows)
    n = len(population.rows)
    truth = population.truth
    if not truth or any(not 0 <= a < b < n for a, b in truth):
        raise ValueError("unaligned truth")
    total = comb(n, 2)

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
        "union": measures(set(run.support)),
        "splink_first_rule_counts": run.counts,
        "splink_ns": run.splink_ns,
        "wall_ns": run.wall_ns,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "passed": 100 * len(truth.intersection(run.support)) >= 95 * len(truth)
        and 100 * (total - len(run.support)) >= 20 * total,
    }
    for key, name in STRATEGIES.items():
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
    check_binding()
    for load in (synthetic, procurement, cora):
        print(json.dumps(summary(load()), sort_keys=True, allow_nan=False), flush=True)
