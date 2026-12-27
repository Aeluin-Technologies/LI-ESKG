"""Public research inputs. Only the evaluator can access the reference labels."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import defaultdict
from dataclasses import dataclass
from http.client import HTTPSConnection
from time import sleep
from typing import Literal
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

DATA = {
    "abt-buy": ("Abt-Buy", 1081, 1092, 1097),
    "amazon-google": ("Amazon-GoogleProducts", 1363, 3226, 1300),
    "dblp-acm": ("DBLP-ACM", 2614, 2294, 2224),
    "dblp-scholar": ("DBLP-Scholar", 2616, 64263, 5347),
}
MANNHEIM = "https://data.dws.informatik.uni-mannheim.de/benchmarkmatchingtasks/data/"
PARTS = ("records.zip", "gs_train.csv", "gs_val.csv", "gs_test.csv")
RESOURCES = {
    f"{key}/{part}": MANNHEIM + key + "/" + part for key in DATA for part in PARTS
}
LIMIT = 16 << 20


def fetch(url: str) -> bytes:
    """Allow only listed public endpoints. Reject every redirect."""
    if url not in RESOURCES.values():
        raise ValueError("unapproved source")
    parts = urlsplit(url)
    connection = HTTPSConnection(parts.netloc, timeout=30)
    try:
        connection.request(
            "GET", parts.path, headers={"User-Agent": "LI-ESKG-research/2"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(response.status, "HTTP refusal")
        raw = response.read(LIMIT + 1)
        if not 0 < len(raw) <= LIMIT:
            raise ValueError("input length")
        return raw
    finally:
        connection.close()


def archive(raw: bytes, expected: set[str] | None = None) -> dict[str, bytes]:
    """Bound ZIP metadata, member identities and expansion without extraction."""
    if len(raw) > LIMIT or raw.count(b"PK\x01\x02") > 32:
        raise ValueError("archive limit")
    with ZipFile(io.BytesIO(raw)) as z:
        entries = z.infolist()
        if len(entries) > 32 or sum(m.file_size for m in entries) > 64 << 20:
            raise ValueError("expanded limit")
        names = {m.filename for m in entries}
        if len(names) != len(entries) or (expected is not None and names != expected):
            raise ValueError("unexpected archive members")
        for m in entries:
            if (
                m.filename != m.orig_filename
                or not re.fullmatch(r"[a-zA-Z0-9._ ()/-]{1,128}", m.filename)
                or set(m.filename.rstrip("/").split("/")) & {"", ".", ".."}
                or m.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                or m.flag_bits & 1
            ):
                raise ValueError("unsafe member")
        return {m.filename: z.read(m) for m in entries}


type Pair = tuple[int, int]


@dataclass(frozen=True, slots=True, repr=False)
class Row:
    """Feature-only projection, static unless an event clock is available."""

    key: int
    source: int
    text: tuple[str | None, str | None]
    category: str | None = None
    numeric: int | None = None
    temporal: int | None = None
    time: int | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Population:
    """All reference data stays in the evaluator, indexed in the frozen roster."""

    records: tuple[Row, ...]
    annotation: frozenset[Pair]
    universe: Literal["all_pairs", "cross_source", "listed_pairs"]
    pin: str
    splits: tuple[frozenset[Pair], ...] = ()
    excluded_records: int = 0
    excluded_annotations: int = 0
    conflicting_pairs: int = 0

    def __post_init__(self):
        if (
            not 2 <= len(self.records) <= 70000
            or len({r.key for r in self.records}) != len(self.records)
            or self.universe not in ("all_pairs", "cross_source", "listed_pairs")
            or any(r.source not in (0, 1) for r in self.records)
        ):
            raise ValueError("invalid roster")
        if self.universe == "listed_pairs":
            listed = frozenset().union(*self.splits)
            if (
                len(self.splits) not in (1, 3)
                or sum(map(len, self.splits)) != len(listed)
                or not self.annotation <= listed
            ):
                raise ValueError("ambiguous split universe")
        else:
            if self.splits:
                raise ValueError("unexpected splits")
            listed = self.annotation
        if any(
            not (0 <= i < j < len(self.records))
            or (
                self.universe != "all_pairs"
                and self.records[i].source == self.records[j].source
            )
            for i, j in listed
        ):
            raise ValueError("invalid annotation")

    def pairs(self) -> list[Pair]:
        """Every admissible bounded pair, including non-candidates."""
        if len(self.records) > 864:
            raise ValueError("posterior roster limit")
        if self.splits:
            return sorted(frozenset().union(*self.splits))
        return [
            (i, j)
            for i, row in enumerate(self.records)
            for j in range(i + 1, len(self.records))
            if self.universe == "all_pairs" or row.source != self.records[j].source
        ]


RAW = "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/"
MIRROR = {
    "abt-buy": "Textual/Abt-Buy/abt_buy_raw_data.zip",
    "amazon-google": "Structured/Amazon-Google/amazon_google_raw_data.zip",
    "dblp-acm": "Structured/DBLP-ACM/dblp_acm_raw_data.zip",
    "dblp-scholar": "Structured/DBLP-GoogleScholar/dblp_scholar_raw_data.zip",
}
RESOURCES.update({key: RAW + path for key, path in MIRROR.items()})


PINS = {
    "abt-buy/records.zip": "23a010f59882e37fea90422de8d09ec765dff178912f416b2b0c6d64f7f9a26e",
    "abt-buy/gs_train.csv": "d16b788a23e920b029d7bfc7cb6445bf3bad238a236da9ab59cae9c573801fd5",
    "abt-buy/gs_val.csv": "44daa254be1cea8a9e1a580409c31906966ebcef73b8e38b138b1928fc65de94",
    "abt-buy/gs_test.csv": "2c7746099fb6373816f6f1efdaea56207f500fc7e530e9170165334f769497c4",
    "amazon-google/records.zip": "d2851dd96a2a58c77323b41ce6340f7a7d39c3569e7a3756bdd6785abc8fc24d",
    "amazon-google/gs_train.csv": "e2d65a7464aeff3a08477f756809a9dd03814fd3d8923b08b59a1295c4829651",
    "amazon-google/gs_val.csv": "c6edc8110ecc30c3bdfdc85cb4238deb765d4c3fb046b5b7148f3d6fa7d8f975",
    "amazon-google/gs_test.csv": "15a5a1d4506879b825b0dfe862b5ab580838612442227ee8825193f31b69dc8f",
    "dblp-acm/records.zip": "19baf80cd64d5d0b0b4d572bc22a0acb7959a9eea8a4e01f0f2ff82129b0aa73",
    "dblp-acm/gs_train.csv": "3cee91d9bd9c5db55e8a8ce971f7341aeba1136dc85755228030f5bf66aab2d5",
    "dblp-acm/gs_val.csv": "5060c36eafe5d011f2350813424da4ca50a36af8273fbde7093a3a6a8f53b3c4",
    "dblp-acm/gs_test.csv": "3fa9c72873ae31f576ce8c307e56ceee0986a7ceeeaef0af861719811c341cac",
    "dblp-scholar/records.zip": "ba37e4bc653581ab0b94ac7afefb5c7d0b7d2ad19bc615c63949d14fb866a50d",
    "dblp-scholar/gs_train.csv": "5343b2ffaabc72d9184202fd7d1075eae5051ff46d846e6063bf9b806990082c",
    "dblp-scholar/gs_val.csv": "f14b8e1fc3b4a5fe8c73cd8573689ff088b479718140b58850524a68e244e0ba",
    "dblp-scholar/gs_test.csv": "be3f288e37bc6828422a31b74673c9ec121ecc8feb72bdb09b60ea90345da950",
    "abt-buy": "3f820d869bae1b7cc94b39970714f20bd02a528bbc60450f3bfdf21110d17c80",
    "amazon-google": "083bb82761b2cc7e08eae925ea71f1623c3bc07d3444bd4d9a66da03941a3e07",
    "dblp-acm": "cc06e2881cdde3efdccb399b1357171c07d720b47ee7ebe19b66daf9d7c2aef1",
    "dblp-scholar": "77222c9038e3d67190dc4368eb48221e9d32272cdf6f04cc042613ac137d746e",
}
NAMES = {
    "abt-buy": ("abt", "buy"),
    "amazon-google": ("amazon", "google"),
    "dblp-acm": ("DBLP", "ACM"),
    "dblp-scholar": ("DBLP", "Scholar"),
}


def _raw(key: str) -> bytes:
    if key not in PINS:
        raise ValueError("unapproved edition")
    if "/" in key:
        sleep(5)
    for retry in (0, 15, 30):
        if retry:
            sleep(retry)
        try:
            raw = fetch(RESOURCES[key])
            break
        except OSError as err:
            if err.errno != 429 or retry == 30:
                raise
    if hashlib.sha256(raw).hexdigest() != PINS[key]:
        raise ValueError("digest")
    return raw


def _files(key: str, mannheim: bool):
    if mannheim:
        folder = "record_descriptions/"
        a, b = [
            folder + str(i) + "_" + name + ".csv"
            for i, name in enumerate(NAMES[key], 1)
        ]
        data = archive(_raw(key + "/records.zip"), {folder, a, b})
        return [data[a], data[b]] + [_raw(key + "/" + part) for part in PARTS[1:]]
    a, b, c = "tableA.csv", "tableB.csv", "matches.csv"
    data = archive(_raw(key), {a, b, c})
    return [data[a], data[b], data[c]]


def _table(data: bytes):
    try:
        text = data.decode("utf-8-sig")
        encoding = "utf-8"
    except UnicodeError:
        text = data.decode("latin1")
        encoding = "latin1"
    result = []
    for row in csv.reader(io.StringIO(text, newline=""), strict=True):
        if (
            not 1 <= len(row) <= 10
            or len(result) > 120000
            or any(len(x) > 65536 for x in row)
        ):
            raise ValueError("parse bound")
        result.append(row)
    return encoding, result


def _record(key: int, source: int, fields: dict[str, str]) -> Row:
    def cleaned(value):
        return " ".join(re.findall(r"\w+", value.casefold())) or None

    primary = cleaned(fields.get("name", fields.get("title", "")))
    secondary = cleaned(fields.get("authors", fields.get("description", "")))
    category = cleaned(fields.get("manufacturer", fields.get("venue", "")))
    year = fields.get("year", "").strip()
    tick = int(year) if re.fullmatch(r"[12][0-9]{3}", year) else None
    price = fields.get("price", "").strip().removeprefix("$").replace(",", "")
    cents = None
    if re.fullmatch(r"[0-9]{1,5}(?:\.[0-9]{1,2})?", price):
        whole, _, fraction = price.partition(".")
        cents = int(whole) * 100 + int(fraction.ljust(2, "0"))
    return Row(key, source, (primary, secondary), category, cents, tick)


def _quarantine(labels: dict[Pair, set[bool]]) -> set[int]:
    """Exclude every endpoint of a conflict and its entire possible positive component."""
    graph = defaultdict(set)
    bad = set()
    for (i, j), values in labels.items():
        if True in values:
            graph[i].add(j)
            graph[j].add(i)
        if len(values) > 1:
            bad.update((i, j))
    pending = list(bad)
    while pending:
        for neighbour in graph[pending.pop()]:
            if neighbour not in bad:
                bad.add(neighbour)
                pending.append(neighbour)
    return bad


def load_public(dataset: str, *, conflict_diagnostic: bool = False) -> Population:
    """Load one digest-pinned edition. Never substitute blocked pairs for full linkage."""
    key = dataset.removeprefix("mannheim-")
    if key not in DATA:
        raise ValueError("unknown dataset")
    mannheim = dataset != key

    def canonical(value: str) -> str:
        return value.casefold() if mannheim and key.startswith("dblp-") else value

    raw = _files(key, mannheim)
    records = []
    indices = []
    for source, data in enumerate(raw[:2]):
        _, table = _table(data)
        index = {}
        header = [x.strip().lower() for x in table[0]]
        for row in table[1:]:
            endpoint = canonical(row[0])
            if not endpoint or endpoint in index:
                raise ValueError("ambiguous identifier")
            index[endpoint] = len(records)
            records.append(
                _record(
                    len(records), source, dict(zip(header[1:], row[1:], strict=True))
                )
            )
        indices.append(index)
    labels = defaultdict(set)
    splits = []
    aliases = ({}, {})
    total = 0
    for data in raw[2:]:
        _, table = _table(data)
        edges = set()
        for row in table[1:]:
            if len(row) != (3 if mannheim else 2):
                raise ValueError("mapping schema")
            a, b = canonical(row[0]), canonical(row[1])
            if any(
                aliases[i].setdefault(token, row[i]) != row[i]
                for i, token in enumerate((a, b))
            ):
                raise ValueError("annotation key collision")
            if a not in indices[0] or b not in indices[1]:
                raise ValueError("unresolved annotation endpoint")
            pair = indices[0][a], indices[1][b]
            if mannheim and row[2].lower() not in ("true", "false", "1", "0"):
                raise ValueError("mapping label")
            positive = not mannheim or row[2].lower() in ("true", "1")
            if positive in labels[pair]:
                raise ValueError("duplicate annotation")
            total += 1
            labels[pair].add(positive)
            edges.add(pair)
        if mannheim:
            splits.append(frozenset(edges))
    pin = (
        hashlib.sha256(
            "".join(PINS[key + "/" + part] for part in PARTS).encode()
        ).hexdigest()
        if mannheim
        else PINS[key]
    )
    conflicts = sum(len(v) > 1 for v in labels.values())
    excluded = set()
    if conflicts:
        if not conflict_diagnostic or dataset != "mannheim-abt-buy" or conflicts != 6:
            raise ValueError("conflicting annotations")
        excluded = _quarantine(labels)
    index = {
        k: i for i, k in enumerate(j for j in range(len(records)) if j not in excluded)
    }

    def remaining(edges):
        return frozenset(
            (index[i], index[j]) for i, j in edges if i in index and j in index
        )

    splits = tuple(remaining(edges) for edges in splits)
    return Population(
        tuple(records[i] for i in index),
        remaining(k for k, v in labels.items() if v == {True}),
        "listed_pairs" if mannheim else "cross_source",
        pin,
        splits,
        len(excluded),
        total - sum(map(len, splits)) if mannheim else 0,
        conflicts,
    )
