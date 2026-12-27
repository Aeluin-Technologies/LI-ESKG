"""Private T1 scale control with long entity histories and set-valued reports.

All queries are selected from measured fields before accessing scoring labels.
Only the aggregate JSONL envelope may leave the synthetic worker.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import defaultdict
from itertools import combinations
from typing import TypedDict

import licorne
import numpy as np
from numpy.typing import NDArray

from .methods import PRIORS
from .posterior import diagnose, tails
from .scale import F, M, N, limits, usage

SEED = 20270111
SIZES = (504, 864, N)
BUDGET = {
    "chains": 4,
    "burn": 512,
    "draws": 1024,
    "bytes": 536870912,
    "work": 100_000_000_000,
    "seed": SEED,
}
DRAW_COUNT = 4096
MINUTE = 60.0
CUT = 330
CHANGE = 161
QUERY_COUNT = 16
STATES = 4
REGIMES = 2
WIDTH = 2
type Pair = tuple[int, int]
type Vector = NDArray[np.float64]


class Mask(TypedDict, total=False):
    kind: str
    rate: float
    rates: list[float]


class Channel(TypedDict):
    sensitivity: float
    specificity: float
    omission: float
    introduction: float
    missing: Mask


class Epoch(TypedDict):
    since: int
    shock: float
    clean: list[Channel]
    degraded: list[Channel]


class Row(TypedDict):
    source: int
    valid_at: int
    observed_at: int
    recorded_at: int
    context: bool
    reports: list[list[int] | None]


class Version(TypedDict):
    since: int
    values: list[list[int]]


class History(TypedDict):
    versions: list[Version]


class Scenario(TypedDict):
    weight: float
    prior: list[float]
    features: list[dict[str, object]]
    sources: list[list[Epoch]]


class Projection(TypedDict):
    version: str
    known_at: int
    domains: list[int]
    classes: list[int]
    states: list[History]
    scenarios: list[Scenario]
    rows: list[Row]


class Request(TypedDict):
    projection: Projection
    budget: dict[str, int]
    selection: dict[str, object]
    anchor: dict[str, int]
    guides: list[Pair]
    queries: list[Pair]


def _guide_count(n: int) -> int:
    if type(n) is not int or n not in SIZES:
        raise ValueError("unregistered scale")
    return M if n == N else 8000


def reservation(n: int) -> tuple[int, int]:
    """Independently reproduce indexed and anchor reservations before solving."""
    m = _guide_count(n)
    q, h, t = QUERY_COUNT, STATES, REGIMES
    levels = (n - 1).bit_length() + 1
    draws = BUDGET["draws"] * BUDGET["chains"]
    sweeps = (BUDGET["burn"] + BUDGET["draws"] + 1) * BUDGET["chains"]
    work = (
        sweeps * (n * (h * (8 * levels + 48 + 16 * t) + 64) + q * h * 4 * levels)
        + m
        + q
    )
    space = (
        65536
        + 1024 * n
        + 64 * n * h * (t + 1)
        + 192 * q
        + 32 * m
        + draws * (8 * n + 128)
    )
    work += draws * n * (8 * h * t + 16) + n * t * h * h + 4 * h * WIDTH
    space += 65536 + 64 * n + 128 * h * WIDTH
    if (
        work > BUDGET["work"]
        or space > BUDGET["bytes"]
        or draws != DRAW_COUNT
        or n * h * t * WIDTH * F > 64_000_000
        or m > min(524288, n * (n - 1) // 2)
    ):
        raise ValueError("scale admission")
    return work, space


def _channel(source: int, field: int, later: int, poor: int, regime: int) -> Channel:
    mask: Mask
    if field % 3 == 0:
        mask = {"kind": "mcar", "rate": 0.06 + 0.04 * poor}
    elif field % 3 == 1:
        mask = {"kind": "mar", "rates": [0.05, 0.18]}
    else:
        mask = {"kind": "mnar", "rates": [0.06, 0.22]}
    return {
        "sensitivity": 0.86 - 0.003 * source - 0.15 * poor + 0.02 * later,
        "specificity": 0.88 - 0.002 * field - 0.13 * poor - 0.01 * regime,
        "omission": 0.07 + 0.06 * poor + 0.01 * regime,
        "introduction": 0.04 + 0.05 * poor,
        "missing": mask,
    }


def _scenario(r: int) -> Scenario:
    sources: list[list[Epoch]] = []
    for s in range(F):
        epochs: list[Epoch] = []
        for era, since in enumerate((0, CHANGE)):
            epochs.append(
                {
                    "since": since,
                    "shock": 0.06 + 0.006 * s + 0.025 * era + 0.01 * r,
                    "clean": [_channel(s, j, era, 0, r) for j in range(F)],
                    "degraded": [_channel(s, j, era, 1, r) for j in range(F)],
                }
            )
        sources.append(epochs)
    return {
        "weight": 0.5,
        "prior": [0.25] * 4,
        "features": [
            {
                "at": 1,
                "left": {"field": 0, "value": 1},
                "right": {"field": 1, "value": 0},
                "log_weight": 0.35,
            },
            {
                "at": 161,
                "left": {"field": 0, "value": 0},
                "right": None,
                "log_weight": -0.15,
            },
        ],
        "sources": sources,
    }


def _version(h: int, era: int) -> Version:
    first = (([0], [1], [0, 1], [1]), ([0], [0, 1], [1], [0]))[era][h]
    values = [first]
    for j in range(1, F):
        values.append(
            [0, 1]
            if (h + j + era) % 5 == 0
            else [((h >> (j % 2)) + j + era * (j % 3 == 0)) % 2]
        )
    return {"since": CHANGE if era else 0, "values": values}


def _measure(
    rng: random.Random, channel: Channel, truth: list[int], context: bool
) -> list[int] | None:
    mask = channel["missing"]
    if mask["kind"] == "mcar":
        rate = mask["rate"]
    elif mask["kind"] == "mar":
        rate = mask["rates"][int(context)]
    else:
        rate = mask["rates"][int(len(truth) > 1)]
    if rng.random() < rate:
        return None
    outcome = []
    for option in range(WIDTH):
        if option in truth:
            included = (
                rng.random() < channel["sensitivity"]
                and rng.random() >= channel["omission"]
            )
        else:
            included = (
                rng.random() >= channel["specificity"]
                or rng.random() < channel["introduction"]
            )
        if included:
            outcome.append(option)
    return outcome


def sample(n: int) -> tuple[Projection, tuple[int, ...]]:
    """Return only public design and measurements plus a separate scoring key."""
    reservation(n)
    entities, events, measurement, order = (
        random.Random(f"T1/{SEED}/{n}/{purpose}")
        for purpose in ("entities", "events", "measurement", "order")
    )
    states: list[History] = [
        {"versions": [_version(h, era) for era in range(2)]} for h in range(STATES)
    ]
    scenarios = [_scenario(r) for r in range(REGIMES)]
    law = entities.choice(scenarios)
    # Independent generator of the two declared membership tilts.
    weights = []
    for state in states:
        old, new = state["versions"]
        pair = 1 in old["values"][0] and 0 in old["values"][1]
        weights.append(math.exp(0.35 * pair - 0.15 * (0 in new["values"][0])))
    long_count = 6 if n == N else 1
    lengths = [320] * long_count + [2] * ((n - 320 * long_count) // 2)
    observed: list[tuple[Row, int]] = []
    for group, length in enumerate(lengths):
        history = entities.choices(states, weights=weights, k=1)[0]
        times = (
            range(1, 321) if length == 320 else sorted(events.sample(range(1, 321), 2))
        )
        for valid in times:
            source = events.randrange(F)
            observed_at = valid + events.randrange(4)
            recorded = observed_at + events.randrange(1, 5)
            context = events.random() < 0.5
            values = history["versions"][int(valid >= CHANGE)]["values"]
            epoch = law["sources"][source][int(observed_at >= CHANGE)]
            channels = (
                epoch["degraded"]
                if measurement.random() < epoch["shock"]
                else epoch["clean"]
            )
            reports = [
                _measure(measurement, c, y, context)
                for c, y in zip(channels, values, strict=True)
            ]
            row: Row = {
                "source": source,
                "valid_at": valid,
                "observed_at": observed_at,
                "recorded_at": recorded,
                "context": context,
                "reports": reports,
            }
            observed.append((row, group))
    order.shuffle(observed)
    return {
        "version": "set_trajectory_v1",
        "known_at": CUT,
        "domains": [WIDTH] * F,
        "classes": [0, 0, 1, 1],
        "states": states,
        "scenarios": scenarios,
        "rows": [r for r, _ in observed],
    }, tuple(g for _, g in observed)


def prepare(data: Projection) -> Request:
    """Build bounded guides from checked sets. No labels enter this function."""
    rows = data["rows"]
    n = len(rows)
    reservation(n)
    maximum = _guide_count(n)
    groups: defaultdict[tuple[int, ...], list[int]] = defaultdict(list)
    anchor = None
    for i, r in enumerate(rows):
        value = r["reports"][0]
        if value is not None:
            groups[tuple(value)].append(i)
            if anchor is None and r["valid_at"] >= CHANGE:
                anchor = i
    edges: list[Pair] = []
    for group in groups.values():
        for pair in combinations(group, 2):
            edges.append(pair)
            if len(edges) == maximum:
                break
        if len(edges) == maximum:
            break
    if len(edges) != maximum or anchor is None:
        raise ValueError("insufficient measured support")
    edges.sort()
    queries = edges[:: maximum // QUERY_COUNT]
    return {
        "projection": data,
        "budget": dict(BUDGET),
        "selection": {"profile": "custom_partition_model", "prior": dict(PRIORS[2])},
        "anchor": {"row": anchor, "earlier": 1, "field": 0},
        "guides": edges,
        "queries": queries,
    }


class Score(TypedDict):
    mean_probability: float
    brier: float
    log_loss: float | str
    impossible: int


class Comparison(TypedDict):
    positive: int
    prior: Score
    posterior: Score


def comparison(
    labels: tuple[int, ...], queries: list[Pair], p: Vector, q: Vector
) -> Comparison:
    """Compare two direct tails against M-EP(1,0) on exactly these pairs."""
    n = len(labels)
    _guide_count(n)
    if (
        len(queries) != QUERY_COUNT
        or sorted(set(queries)) != queries
        or any(not 0 <= i < j < n for i, j in queries)
        or p.shape != (QUERY_COUNT,)
        or q.shape != p.shape
        or not np.all(
            (0 <= p) & (p <= 1) & (0 <= q) & (q <= 1) & (np.abs(p + q - 1) < 1e-10)
        )
    ):
        raise ValueError("invalid score support")
    truth = np.array([labels[i] == labels[j] for i, j in queries])

    def score(yes: Vector, no: Vector) -> Score:
        mass = np.where(truth, yes, no)
        zeros = int(np.count_nonzero(mass == 0))
        return {
            "mean_probability": float(yes.mean()),
            "brier": float(np.square(np.where(truth, no, yes)).mean()),
            "log_loss": "infinite" if zeros else float(-np.log(mass).mean()),
            "impossible": zeros,
        }

    return {
        "positive": int(truth.sum()),
        "prior": score(
            np.full_like(p, 1 / (n + 1), dtype=float),
            np.full_like(q, n / (n + 1), dtype=float),
        ),
        "posterior": score(p, q),
    }


def _diagnostics(report: dict, queries: list[Pair]) -> dict[str, object]:
    result = diagnose(report, queries, 4, list(range(4)), list(range(4, 16)))
    if "metrics" not in result:
        raise ValueError("invalid monitored traces")
    metrics = list(result["metrics"].values())
    output: dict[str, object] = {
        "status": result["status"],
        "monitored": len(metrics),
        "unmonitored": result["unmonitored"],
        "valid": sum(int(x["valid"]) for x in metrics),
        "constant": sum(x["reason"] == "constant" for x in metrics),
        "max_conditional_gap": result["conditional_gap"],
        "max_empirical_gap": result["empirical_gap"],
    }
    for name in ("rank", "folded", "bulk", "tail", "mcse"):
        values = [x[name] for x in metrics if name in x]
        output[name] = {
            "defined": len(values),
            "min": min(values, default=None),
            "max": max(values, default=None),
        }
    return output


def _check(report: dict, n: int) -> None:
    if (
        report["origin"] != "set_trajectory_v1"
        or report["publishable"] is not False
        or report["abstain"] is not True
        or report["known_at"] != CUT
        or report["method"] != "indexed_collapsed"
        or report["scenario_count"] != REGIMES
        or len(report["worlds"]) != DRAW_COUNT
        or any(len(w) != n for w in report["worlds"])
        or len(report["scenarios"]) != DRAW_COUNT
        or len(report["anchor"]["log_states"]) != STATES
        or report["anchor"]["disagrees"] is None
        or (report["work"], report["bytes"]) != reservation(n)
    ):
        raise ValueError("unexpected T1 execution")


def run(n: int) -> dict[str, object]:
    """Measure one predeclared synthetic run. No raw fields or labels escape."""
    start = time.perf_counter()
    worker = limits()
    projection, labels = sample(n)
    prepared = time.perf_counter()
    request = prepare(projection)
    encoded = json.dumps(request, allow_nan=False, separators=(",", ":"))
    if not encoded.isascii() or len(encoded) > 16 << 20:
        raise ValueError("input envelope exceeded")
    indexed = time.perf_counter()
    raw = licorne.general_truth_v1(encoded)
    if not raw.isascii() or len(raw) > 256 << 20:
        raise ValueError("output envelope exceeded")
    report = json.loads(raw)
    _check(report, n)
    inferred = time.perf_counter()
    queries = request["queries"]
    diagnostics = _diagnostics(report, queries)
    empirical = comparison(labels, queries, *tails(report, queries))
    p, q = (
        np.array(report[key], dtype=float) for key in ("probabilities", "complements")
    )
    if np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("lost conditional tail")
    conditional = comparison(labels, queries, p, q)
    stats = usage()
    elapsed = time.perf_counter() - start
    # Retain numerical worker observations only. No raw environment text.
    numeric_worker = {
        k: worker[k]
        for k in (
            "verified",
            "cpus",
            "online",
            "quota",
            "ram_bytes",
            "guest_physical_bytes",
            "reference_cores",
            "reference_ram",
        )
    }
    return {
        "status": "computed",
        "n": n,
        "fields": F,
        "sources": F,
        "histories": STATES,
        "scenarios": REGIMES,
        "long_entities": 6 if n == N else 1,
        "reports_per_long_entity": 320,
        "guides": len(request["guides"]),
        "queries": len(queries),
        "worker": numeric_worker,
        "budget": BUDGET,
        "draws": DRAW_COUNT,
        "method": report["method"],
        "diagnostics": diagnostics,
        "conditional_comparison": conditional,
        "empirical_diagnostic": empirical,
        "seconds": {
            "prepare": prepared - start,
            "index_and_encode": indexed - prepared,
            "inference_and_decode": inferred - indexed,
            "diagnose_and_score": elapsed - (inferred - start),
            "total": elapsed,
        },
        "usage": stats,
        "reservation": [report["work"], report["bytes"]],
        "codec_bytes": {"input": len(encoded), "output": len(raw)},
        "reference_pass": bool(
            worker["verified"]
            and elapsed <= 30 * MINUTE
            and stats["max_rss_kib"] <= 16 << 20
        ),
    }


def envelope(result: dict[str, object]) -> str:
    """One bounded private record, permanently ineligible for publication."""
    text = json.dumps(
        result
        | {
            "protocol": "T1_scale",
            "eligible": False,
            "abstain": True,
            "publication": False,
        },
        allow_nan=False,
        separators=(",", ":"),
    )
    if len(text) + 1 >= 256 << 10:
        raise ValueError("aggregate envelope exceeded")
    return text


def main() -> None:
    """Emit a single safe refusal on any worker, codec or solver failure."""
    n = None
    try:
        if len(sys.argv) != 2 or sys.argv[1] not in {str(k) for k in SIZES}:
            raise ValueError("unregistered scale")
        n = int(sys.argv[1])
        message = envelope(run(n))
    except (
        ValueError,
        TypeError,
        ArithmeticError,
        RuntimeError,
        MemoryError,
        OSError,
        KeyError,
        IndexError,
    ):
        print(
            envelope({"n": n, "status": "refused", "reference_pass": False}), flush=True
        )
        raise SystemExit(1) from None
    print(message)


if __name__ == "__main__":
    main()
