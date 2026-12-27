"""Evaluate schema-pinned document retrieval and gate the remote run."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Iterator

import panel
import retrieval as original
import retrieval_v2 as prior
from retrieval import Pair, Population, Row
from retrieval_v2 import FieldSchema


def check_schema() -> None:
    """The selected width must never depend on row mix in the new profile."""
    for rows in (
        (Row("abc", "", ()),),
        (Row("abc" * 24, "", ()),),
        (Row("", "", ()),),
    ):
        if prior.width(rows, FieldSchema.NAME) != 3:
            raise ValueError("name schema drift")
        if prior.width(rows, FieldSchema.PUBLICATION_TITLE) != 7:
            raise ValueError("title schema drift")
        if prior.profile_pin("same", rows, FieldSchema.NAME) == prior.profile_pin(
            "same", rows, FieldSchema.PUBLICATION_TITLE
        ):
            raise ValueError("unbound selection schema")


def csv_rows(name: str, size: int, digest: str) -> list[list[str]]:
    """Authenticate the R-universe export before accessing its fields."""
    raw = original.download(
        "cleanzr.r-universe.dev", f"/restaurant/data/{name}/csv", size
    )
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Restaurant snapshot changed")
    return list(csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True))


def restaurant(*, development: bool = False) -> Population:
    """A fixed, independently published sample of business listings."""
    source = csv_rows(
        "restaurant",
        66805,
        "495e2797f01a630c7024a6382f1bf107b628d4c7cfcf3c49c2f5cba9157b1b4e",
    )
    if len(source) != 865 or source[0] != [
        "id",
        "name",
        "addr",
        "city",
        "phone",
        "type",
        "class",
    ]:
        raise ValueError("Restaurant roster")

    def normalize(value: str) -> str:
        return "" if value in ("NA", "") else panel.normalize(value)

    rows: dict[str, Row] = {}
    for key, name, address, city, _, _, _ in source[1:]:
        if not key or key in rows:
            raise ValueError("Restaurant duplicate or absent key")
        context = tuple(
            f"{k}:{v}" for k, v in enumerate((normalize(address), normalize(city))) if v
        )
        rows[key] = Row(normalize(name), "", context)
    sample = sorted(rows, key=lambda key: hashlib.sha256(key.encode()).digest())[:504]
    labels = csv_rows(
        "restaurant_gold",
        1366,
        "04b29a328bcf0098ac49567b6a1b6e2ac3fa79641ee60c946f883aba7f8c1381",
    )
    if labels[0] != ["class", "id_1", "id_2"]:
        raise ValueError("Restaurant label columns")
    if development:
        index = {k: i for i, k in enumerate(rows)}
        remaining = prior.unseen(
            set(index.values()),
            {index[k] for k in sample},
            {(index[a], index[b]) for _, a, b in labels[1:]},
        )
        sample = [k for k in rows if index[k] in remaining]
    pos = {k: i for i, k in enumerate(sample)}
    truth: set[Pair] = set()
    for _, a, b in labels[1:]:
        if a == b or a not in rows or b not in rows:
            raise ValueError("Restaurant annotation")
        if a in pos and b in pos:
            truth.add((min(pos[a], pos[b]), max(pos[a], pos[b])))
    name = "restaurant-dev" if development else "restaurant"
    return Population(name, tuple(rows[k] for k in sample), frozenset(truth))


def panels() -> Iterator[tuple[FieldSchema, Population]]:
    """Bind each loader to its field schema before inspecting retrieval results."""
    yield FieldSchema.NAME, original.synthetic()
    yield FieldSchema.NAME, original.procurement()
    yield FieldSchema.PUBLICATION_TITLE, original.cora()
    yield FieldSchema.NAME, prior.synthetic_holdout()
    yield FieldSchema.PUBLICATION_TITLE, prior.cora_holdout()
    yield FieldSchema.NAME, prior.synthetic_holdout(seed=196613)
    yield FieldSchema.NAME, restaurant()


def main() -> None:
    """Emit every panel and fail CI if even one misses either frozen threshold."""
    original.check_binding()
    prior.check_contract()
    check_schema()
    failed: list[str] = []
    for schema, population in panels():
        result = prior.summary(population, schema)
        result["schema"] = schema.value
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        if result.get("passed") is not True:
            failed.append(population.name)
    if failed:
        raise SystemExit("retrieval gates failed for " + ", ".join(failed))


if __name__ == "__main__":
    main()
