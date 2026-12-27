"""Bounded in-memory retrieval on an already authorized, normalized projection."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import comb, isfinite
from time import perf_counter_ns

import duckdb

type Pair = tuple[int, int]
type Features = tuple[float, float, bool, bool, bool]
STRATEGIES = ("exact", "multipass", "text", "union", "exhaustive")
_MAX_ROWS = 1000
_MAX_PAIRS = comb(_MAX_ROWS, 2)


@dataclass(frozen=True, slots=True)
class Buyer:
    """Unique opaque key and Python 3.13 case-folded, space-separated words."""

    key: int
    name: str
    street: str
    locality: str
    postcode: str
    country: str


@dataclass(frozen=True, slots=True)
class Panel:
    """Ordered pairs and aligned unique rule names, timed from connection to close."""

    strategy: str
    pairs: tuple[Pair, ...]
    rules: tuple[tuple[str, ...], ...]
    elapsed_ns: int


def _validate(
    rows: tuple[Buyer, ...], budget: int, pairs: tuple[Pair, ...] | None
) -> None:
    if (
        type(budget) is not int
        or not 0 <= budget <= _MAX_PAIRS
        or len(rows) > _MAX_ROWS
    ):
        raise ValueError("invalid study budget")
    count = comb(len(rows), 2) if pairs is None else len(pairs)
    if count > budget:
        raise ValueError("insufficient pair budget")
    keys: set[int] = set()
    for row in rows:
        if (
            type(row.key) is not int
            or not 0 <= row.key < 2**63
            or row.key in keys
        ):
            raise ValueError("invalid or duplicate local key")
        keys.add(row.key)
        for field in (
            row.name,
            row.street,
            row.locality,
            row.postcode,
            row.country,
        ):
            if (
                type(field) is not str
                or len(field) > 512
                or field != " ".join(re.findall(r"\w+", field.casefold()))
            ):
                raise ValueError("invalid normalized buyer field")
    previous = (-1, -1)
    for left, right in pairs or ():
        if (
            type(left) is not int
            or type(right) is not int
            or left not in keys
            or right not in keys
            or left >= right
            or (left, right) <= previous
        ):
            raise ValueError("invalid comparison pair order or endpoint")
        previous = left, right


@contextmanager
def _projection(rows: tuple[Buyer, ...]) -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect(
        ":memory:",
        config={
            "threads": "1",
            "memory_limit": "256MB",
            "max_temp_directory_size": "0B",
            "enable_external_access": "false",
        },
    ) as db:
        db.execute(
            """
            CREATE TABLE buyers AS
            SELECT unnest(?::BIGINT[]) AS id, unnest(?::VARCHAR[]) AS nm,
                   unnest(?::VARCHAR[]) AS street, unnest(?::VARCHAR[]) AS locality,
                   unnest(?::VARCHAR[]) AS postcode
            """,
            [
                [r.key for r in rows],
                [r.name for r in rows],
                [r.street for r in rows],
                [r.locality for r in rows],
                [r.postcode for r in rows],
            ],
        )
        yield db


_EXACT = {"name": "a.nm <> '' AND a.nm = b.nm"}
_MULTI = {
    **_EXACT,
    "locality_street": "a.locality <> '' AND a.locality = b.locality AND a.street <> '' AND a.street = b.street",
    "locality_postcode": "a.locality <> '' AND a.locality = b.locality AND a.postcode <> '' AND a.postcode = b.postcode",
    "postcode_token": "a.postcode <> '' AND a.postcode = b.postcode AND list_has_any(a.tokens, b.tokens)",
}
_TEXT = {"trigram": "list_has_any(a.grams, b.grams)"}
_RULES = (_EXACT, _MULTI, _TEXT, {**_MULTI, **_TEXT}, {"all": "TRUE"})
_TOKENS = "list_distinct(string_split(nullif(nm, ''), ' ')) AS tokens"
_GRAMS = "list_distinct(list_transform(range(1, length(nm) - 1), lambda i: substr(nm, i, 3))) AS grams"


def _key(left: object, right: object) -> Pair:
    if type(left) is not int or type(right) is not int or left >= right:
        raise ValueError("invalid pair returned by engine")
    return left, right


def _panel(
    rows: tuple[Buyer, ...], strategy: str, rules: dict[str, str]
) -> Panel:
    start = perf_counter_ns()
    names = sorted(rules)
    with _projection(rows) as db:
        columns = ["*"]
        if "postcode_token" in rules:
            columns.append(_TOKENS)
        if "trigram" in rules:
            columns.append(_GRAMS)
        db.execute(
            "CREATE TABLE features AS SELECT "
            + ", ".join(columns)
            + " FROM buyers"
        )
        mask = " + ".join(
            f"CASE WHEN {rules[name]} THEN {1 << i} ELSE 0 END"
            for i, name in enumerate(names)
        )
        result = db.execute(
            f"""
            SELECT * FROM (
                SELECT a.id AS lhs, b.id AS rhs, {mask} AS hits
                FROM features a JOIN features b ON a.id < b.id
            ) WHERE hits > 0 ORDER BY lhs, rhs
            """
        )
        provenance = {
            bits: tuple(name for i, name in enumerate(names) if bits & (1 << i))
            for bits in range(1, 1 << len(names))
        }
        pairs: list[Pair] = []
        reasons: list[tuple[str, ...]] = []
        while batch := result.fetchmany(2048):
            for left, right, bits in batch:
                pair = _key(left, right)
                if (
                    (pairs and pair <= pairs[-1])
                    or type(bits) is not int
                    or bits not in provenance
                ):
                    raise ValueError("invalid candidate result")
                pairs.append(pair)
                reasons.append(provenance[bits])
    if strategy == "exhaustive" and len(pairs) != comb(len(rows), 2):
        raise ValueError("incomplete exhaustive retrieval")
    ordered, aligned = tuple(pairs), tuple(reasons)
    return Panel(strategy, ordered, aligned, perf_counter_ns() - start)


def generate(rows: tuple[Buyer, ...], budget: int) -> tuple[Panel, ...]:
    """Run five independent retrieval plans or reject the entire over-budget study."""
    _validate(rows, budget, None)
    return tuple(
        _panel(rows, strategy, rules)
        for strategy, rules in zip(STRATEGIES, _RULES, strict=True)
    )


def _features(
    jw: object, jac: object, street: object, town: object, code: object
) -> Features:
    if (
        type(jw) is not float
        or not isfinite(jw)
        or not 0 <= jw <= 1
        or type(jac) is not float
        or not isfinite(jac)
        or not 0 <= jac <= 1
        or type(street) is not bool
        or type(town) is not bool
        or type(code) is not bool
    ):
        raise ValueError("invalid comparison features")
    return jw, jac, street, town, code


def compare(
    rows: tuple[Buyer, ...], budget: int, pairs: tuple[Pair, ...] | None = None
) -> dict[Pair, Features]:
    """Compute name JW, token Jaccard and nonempty address agreements on requested pairs."""
    _validate(rows, budget, pairs)
    output: dict[Pair, Features] = {}
    with _projection(rows) as db:
        db.execute(f"CREATE TABLE features AS SELECT *, {_TOKENS} FROM buyers")
        source = "features a JOIN features b ON a.id < b.id"
        if pairs is not None:
            db.execute(
                "CREATE TABLE requested AS SELECT unnest(?::BIGINT[]) AS lhs, unnest(?::BIGINT[]) AS rhs",
                [[i for i, _ in pairs], [j for _, j in pairs]],
            )
            source = "requested p JOIN features a ON a.id = p.lhs JOIN features b ON b.id = p.rhs"
        result = db.execute(
            f"""
            SELECT a.id, b.id,
                   CASE WHEN a.nm = '' OR b.nm = '' THEN 0.0
                        ELSE jaro_winkler_similarity(a.nm, b.nm) END,
                   CASE WHEN a.nm = '' OR b.nm = '' THEN 0.0 ELSE len(list_intersect(a.tokens, b.tokens)) /
                            len(list_distinct(list_concat(a.tokens, b.tokens))) END,
                   a.street <> '' AND a.street = b.street,
                   a.locality <> '' AND a.locality = b.locality,
                   a.postcode <> '' AND a.postcode = b.postcode
            FROM {source} ORDER BY a.id, b.id
            """
        )
        while batch := result.fetchmany(2048):
            for left, right, jw, jac, street, town, code in batch:
                key = _key(left, right)
                if key in output or (
                    pairs is not None
                    and (len(output) >= len(pairs) or key != pairs[len(output)])
                ):
                    raise ValueError("unexpected comparison pair")
                output[key] = _features(jw, jac, street, town, code)
    if len(output) != (comb(len(rows), 2) if pairs is None else len(pairs)):
        raise ValueError("incomplete comparison")
    return output
