"""Generate panels outside LI. Only group sizes, noise flags and scores cross stdin."""

import csv
import hashlib
import io
import random
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from itertools import batched, combinations
from pathlib import Path


@dataclass(frozen=True)
class Case:
    """An evaluation group. Labels never enter the score line."""

    panel: str
    labels: tuple[str, ...]
    scores: tuple[float, ...]

    def line(self) -> str:
        """Encode only solver inputs."""
        return " ".join(
            map(
                str,
                (len(self.labels), int(not self.panel.startswith("sn")), *self.scores),
            )
        )


@dataclass(frozen=True)
class Buyer:
    """A normalized record held in evaluator memory only."""

    number: int
    name: str
    address: tuple[str, ...]
    entity: str


def normalize(s: str) -> str:
    """Case-fold and remove punctuation without corpus statistics."""
    return " ".join(re.findall(r"\w+", s.casefold()))


def buyers(archive: Path) -> list[Buyer]:
    """Check publisher inputs, remove NIL and retain no copied files."""
    digest = "71cd1c7dc70e4e306c6d01056951b6b016a99451c16c6031f53efb5cc71faf44"
    if (
        hashlib.file_digest(io.BytesIO(archive.read_bytes()), "sha256").hexdigest()
        != digest
    ):
        raise ValueError("unapproved archive")

    def read(name: str) -> list[list[str]]:
        with zipfile.ZipFile(archive) as source, source.open("SN/" + name) as data:
            return list(csv.reader(io.TextIOWrapper(data, encoding="utf-8")))

    source = read("SN_test.csv")
    truth = read("SN_GT.csv")
    if (
        len(source) != 1001
        or len(truth) != 1001
        or source[0] != ["buyer", "street", "locality", "postcode", "country"]
    ):
        raise ValueError("schema")
    entities: dict[int, str] = {}
    for _, index, col, uri in truth[1:]:
        if col != "0" or not 0 <= int(index) < 1000 or int(index) in entities:
            raise ValueError("label alignment")
        entities[int(index)] = uri.removeprefix("https://www.wikidata.org/wiki/")
    return [
        Buyer(i, normalize(row[0]), tuple(map(normalize, row[1:4])), entities[i])
        for i, row in enumerate(source[1:])
        if re.fullmatch(r"Q[0-9]+", entities[i])
    ]


def group(records: list[Buyer], dev: bool) -> list[tuple[Buyer, ...]]:
    """Partition independent entity folds without gold-directed blocking."""
    rows = (
        r
        for r in records
        if (hashlib.sha256(r.entity.encode()).digest()[0] % 3 == 0) == dev
    )
    return list(batched(sorted(rows, key=lambda r: (r.name, r.number)), 3))


def feature(a: Buyer, b: Buyer, fused: bool) -> int:
    """Use only the two observed records."""
    name = (
        2
        if a.name and a.name == b.name
        else int(bool(set(a.name.split()) & set(b.name.split())))
    )
    address = any(x and x == y for x, y in zip(a.address, b.address, strict=True))
    return name + 3 * int(fused and address)


def procurement(archive: Path) -> list[Case]:
    """Fit Laplace-smoothed pair probabilities in the disjoint development fold."""
    records = buyers(archive)
    train, test = group(records, True), group(records, False)
    cases: list[Case] = []
    for fused in (False, True):
        total: Counter[int] = Counter()
        positive: Counter[int] = Counter()
        for block in train:
            for a, b in combinations(block, 2):
                key = feature(a, b, fused)
                total[key] += 1
                positive[key] += int(a.entity == b.entity)
        panel = "sn_fused" if fused else "sn_name"
        print(
            panel,
            "eligible",
            len(records),
            "training",
            sum(map(len, train)),
            "dev bins",
            sorted(total.items()),
            sorted(positive.items()),
        )
        for block in test:
            bins = (feature(a, b, fused) for a, b in combinations(block, 2))
            scores = tuple((positive[k] + 1) / (total[k] + 2) for k in bins)
            cases.append(Case(panel, tuple(r.entity for r in block), scores))
    return cases


def worlds(prefix: str = "", blocks: int = 0) -> list[str]:
    """Enumerate restricted growth labels with unclustered noise."""
    if len(prefix) == 3:
        return [prefix]
    result = worlds(prefix + "N", blocks)
    for k in range(blocks + 1):
        result.extend(worlds(prefix + str(k), max(blocks, k + 1)))
    return result


def same(a: str, b: str) -> bool:
    """Noise and abstentions never imply a duplicate."""
    return a == b and a not in ("N", "x")


def energy(x: bool, y: bool, method: str) -> float:
    """Compute normalized evidence for a same-referent pair under frozen rates."""

    def weight(truth: bool) -> float:
        first = 0.85 if x == truth else 0.15
        second = 0.8 if y == truth else 0.2
        if method == "single":
            return first
        if method == "naive":
            return first * second
        return first * (0.65 * (x == y) + 0.35 * second)

    positive = weight(True)
    return positive / (positive + weight(False))


def synthetic(seed: int) -> list[Case]:
    """Use paired latent populations and random tapes across four methods."""
    support = worlds()
    if len(set(support)) != 15:
        raise ValueError("partition oracle")
    cases: list[Case] = []
    for method in ("single", "naive", "joint", "drift"):
        rng = random.Random(seed)
        first, second, copy = (
            (0.30, 0.35, 0.85) if method == "drift" else (0.15, 0.20, 0.65)
        )
        for _ in range(256):
            truth = rng.choice(support)
            noise = [0.9 if ((v == "N") ^ (rng.random() < 0.1)) else 0.1 for v in truth]
            pairs: list[float] = []
            for a, b in combinations(truth, 2):
                x = same(a, b) ^ (rng.random() < first)
                copied = rng.random() < copy
                independent = same(a, b) ^ (rng.random() < second)
                pairs.append(energy(x, x if copied else independent, method))
            cases.append(Case(method, tuple(truth), tuple(noise + pairs)))
    return cases
