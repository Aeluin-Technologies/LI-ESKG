"""Inspect the fixed CC BY 4.0 Zenodo edition without extracting archive paths."""

import csv
import gzip
import hashlib
import io
import json
import tarfile
import tempfile
from http.client import HTTPSConnection

PATH = "/records/8164151/files/magellanExistingDatasets.tar.gz?download=1"
LIMIT = 620_000_000


def acquire() -> dict[str, bytes]:
    """Download only to the worker scratch area and report metadata."""
    with tempfile.TemporaryFile() as archive:
        connection = HTTPSConnection("zenodo.org", timeout=90)
        digest = hashlib.sha256()
        published = hashlib.md5(usedforsecurity=False)
        try:
            connection.request(
                "GET", PATH, headers={"User-Agent": "LI-ESKG-research/2"}
            )
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(f"Zenodo HTTP {response.status}")
            while chunk := response.read(1 << 20):
                if archive.tell() + len(chunk) > LIMIT:
                    raise ValueError("archive size limit")
                digest.update(chunk)
                published.update(chunk)
                archive.write(chunk)
        finally:
            connection.close()
        if (
            digest.hexdigest()
            != "e62c3c6012e69fd8c61efec5d5b4ca51a37189f2fe2420931255b98abc1cf7b3"
        ):
            raise ValueError("unapproved archive")
        if published.hexdigest() != "5fb0bbec3869a9d9ce12e9ba6f3fe461":
            raise ValueError("unrecognized edition")
        archive.seek(0)
        expected = {
            f"existingDatasets/{key}/{table}.csv" for key in TASKS for table in TABLES
        }
        data = {}
        with (
            gzip.GzipFile(fileobj=archive) as stream,
            tarfile.open(fileobj=stream, mode="r|", stream=True) as files,
        ):
            total = 0
            for index, file in enumerate(files):
                total += file.size
                if index > 16384 or total > 8 << 30 or file.size < 0:
                    raise ValueError("archive limit")
                if file.name not in expected:
                    continue
                if file.name in data or not file.isfile() or file.size > 16 << 20:
                    raise ValueError("invalid table")
                entry = files.extractfile(file)
                if entry is None:
                    raise ValueError("missing table")
                with entry:
                    data[file.name] = entry.read((16 << 20) + 1)
                if len(data[file.name]) != file.size:
                    raise ValueError("truncated")
        if data.keys() != expected:
            raise ValueError("incomplete edition")
        return data


TASKS = (
    "structured_walmart_amazon",
    "structured_beer",
    "dirty_dblp_acm",
    "structured_dblp_acm",
    "dirty_itunes_amazon",
    "dirty_dblp_scholar",
    "structured_dblp_scholar",
    "structured_itunes_amazon",
    "dirty_walmart_amazon",
)
TABLES = ("tableA", "tableB", "test")


def table(raw: bytes):
    """Use only the two first non-key descriptors for retrieval."""
    text = raw.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    names = [v.lower().strip() for v in next(reader)]
    if not 3 <= len(names) <= 64 or len(set(names)) != len(names):
        raise ValueError("invalid schema")
    for n, row in enumerate(reader):
        if len(row) != len(names) or n >= 70000:
            raise ValueError("invalid record")
        yield dict(zip(names, row, strict=True))


def panel(data: dict[str, bytes]):
    """Use the published test split only. No fitted provider or inferred negatives."""
    from .sources import Row

    maps = [{}, {}]
    rows = []
    for source, name in enumerate(TABLES[:2]):
        for record in table(data[name]):
            key = record.pop("id")
            if key in maps[source] or not key or len(rows) >= 70000:
                raise ValueError("duplicate or empty key")
            maps[source][key] = len(rows)
            x, y, *_ = record.values()
            rows.append(Row(len(rows), source, (x or None, y or None)))
    labels = {}
    for record in table(data["test"]):
        left, right = (
            ("table1.id", "table2.id")
            if "table1.id" in record
            else ("ltable_id", "rtable_id")
        )
        i = maps[0].get(record[left])
        j = maps[1].get(record[right])
        v = record["label"]
        if i is None or j is None or v not in {"0", "1"} or (i, j) in labels:
            raise ValueError("invalid reference")
        labels[i, j] = v == "1"
    if not labels:
        raise ValueError("missing reference")
    return tuple(rows), labels


def listed(raw: bytes) -> dict:
    """Feature-only pairs have no defensible full-population linkage keys."""
    from rapidfuzz import fuzz

    count = positive = hits = negative_hits = 0
    score_sum = [0.0, 0.0]
    for record in table(raw):
        label = record["label"]
        if label not in ("0", "1"):
            raise ValueError("invalid pair label")
        fields = []
        for left, right in (("left_", "right_"), ("ltable_", "rtable_")):
            for column, x in record.items():
                suffix = column.removeprefix(left)
                if (
                    suffix == column
                    or suffix in ("id", "key")
                    or right + suffix not in record
                ):
                    continue
                y = record[right + suffix]
                fields.append((x.casefold().strip(), y.casefold().strip()))
        if not fields:
            raise ValueError("missing pair fields")
        pairs = [(x, y) for x, y in fields[:2] if x and y]
        match = any(set(x.split()) & set(y.split()) for x, y in pairs)
        similarity = max((fuzz.token_sort_ratio(x, y) for x, y in pairs), default=0.0)
        count += 1
        score_sum[int(label)] += similarity
        positive += label == "1"
        hits += match and label == "1"
        negative_hits += match and label == "0"
    if not 0 < positive < count:
        raise ValueError("support")
    return {
        "scope": "published test feature pairs only",
        "listed": count,
        "positive": positive,
        "conditional_hits": hits,
        "conditional_misses": positive - hits,
        "negative_hits": negative_hits,
        "conditional_recall": hits / positive,
        "average_similarity": [
            score_sum[0] / (count - positive),
            score_sum[1] / positive,
        ],
        "publication": False,
        "eligible": False,
    }


def main():
    """Report conditional recall within the official labelled subsets."""
    from .retrieval import indexed

    data = acquire()
    failed = []
    for key in TASKS:
        try:
            test = data[f"existingDatasets/{key}/test.csv"]
            header = next(table(test)).keys()
            if not {"ltable_id", "rtable_id", "table1.id", "table2.id"}.intersection(
                header
            ):
                print(json.dumps({"edition": key, **listed(test)}), flush=True)
                continue
            rows, labels = panel(
                {table: data[f"existingDatasets/{key}/{table}.csv"] for table in TABLES}
            )
            gold = {p for p, v in labels.items() if v}
            stats = indexed(rows, gold, frozenset(labels))
            print(
                json.dumps(
                    {
                        "edition": key,
                        "listed": len(labels),
                        "positive": len(gold),
                        "retrieval": stats,
                        "publication": False,
                    }
                ),
                flush=True,
            )
        except (ValueError, KeyError, csv.Error, StopIteration) as error:
            reason = (
                str(error)
                if str(error)
                in {
                    "index roster",
                    "invalid schema",
                    "invalid record",
                    "invalid reference",
                    "duplicate or empty key",
                    "text index limit",
                    "missing reference",
                }
                else "invalid table"
            )
            print(
                json.dumps(
                    {
                        "edition": key,
                        "reason": reason,
                        "status": "unavailable",
                        "error": type(error).__name__,
                        "publication": False,
                    }
                ),
                flush=True,
            )
            failed.append(key)
    if failed:
        raise ValueError("unsupported edition")


if __name__ == "__main__":
    main()
