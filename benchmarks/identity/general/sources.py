"""Public research inputs. Only the evaluator can access the reference labels."""

from __future__ import annotations

import hashlib
import io
import json
import re
from time import sleep
from dataclasses import dataclass
from typing import Literal
from http.client import HTTPSConnection
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

DATA = {
    "abt-buy": ("Abt-Buy", 1081, 1092, 1097),
    "amazon-google": ("Amazon-GoogleProducts", 1363, 3226, 1300),
    "dblp-acm": ("DBLP-ACM", 2614, 2294, 2224),
    "dblp-scholar": ("DBLP-Scholar", 2616, 64263, 5347),
}
LEIPZIG = "https://dbs.uni-leipzig.de/"
MANNHEIM = "https://data.dws.informatik.uni-mannheim.de/benchmarkmatchingtasks/data/"
PARTS = ("records.zip", "gs_train.csv", "gs_val.csv", "gs_test.csv")
RESOURCES = {
    f"{key}/{folder}": LEIPZIG + folder + item[0] + ".zip"
    for key, item in DATA.items()
    for folder in ("files/datasets/", "file/")
} | {f"{key}/{part}": MANNHEIM + key + "/" + part for key in DATA for part in PARTS}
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


def _discover(key: str) -> dict:
    """Emit only archive metadata and schema tokens, never row values."""
    result = {"resource": key}
    try:
        url = RESOURCES[key]
        raw = fetch(url)
        result.update(sha256=hashlib.sha256(raw).hexdigest(), size=len(raw))
        parts = archive(raw) if url.endswith(".zip") else {"split.csv": raw}
        metadata = {}
        for name, data in parts.items():
            first = data[:1024].split(b"\n", 1)[0].decode("latin1").lower()
            fields = [
                token
                if token
                in {
                    "id",
                    "id1",
                    "id2",
                    "idacm",
                    "iddblp",
                    "idscholar",
                    "idabt",
                    "idbuy",
                    "idamazon",
                    "idgooglebase",
                    "idgoogle",
                    "name",
                    "title",
                    "description",
                    "manufacturer",
                    "price",
                    "authors",
                    "venue",
                    "year",
                    "label",
                    "source",
                    "record",
                    "true",
                    "false",
                    "ltable_id",
                    "rtable_id",
                }
                else "?"
                for token in re.findall("[a-z_]+[0-9]*", first)[:12]
            ]
            metadata[name] = [
                len(data),
                data.count(b"\n"),
                fields,
                first.count(","),
                first.count(";"),
                first.count("\t"),
            ]
        result["members"] = metadata
    except Exception as error:
        result["error"] = type(error).__name__
        if isinstance(error, OSError) and isinstance(error.errno, int):
            result["code"] = error.errno
    return result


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

if __name__ == "__main__":
    for key in MIRROR:
        print(json.dumps(_discover(key)), flush=True)
        sleep(1)
