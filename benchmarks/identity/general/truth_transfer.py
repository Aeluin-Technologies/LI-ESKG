"""Private paired transfer of shared audit weights to fresh T3 instruments."""

from __future__ import annotations

import json
import math
import random
import sys
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from statistics import fmean, stdev
from time import perf_counter

import licorne
from scipy.special import betaln
from scipy.stats import t as student

from .methods import PRIORS
from .truth_oracle import exhaustive

N = 6
PANELS = 1000
SEED = 20270111
QUERIES = list(combinations(range(N), 2))
TOL = 1e-10
CAP = 16 << 10
CLEAN = (((18, 2), (19, 1), (1, 19), (1, 19)), ((14, 6), (15, 5), (4, 16), (3, 17)))
DEGRADED = ((11, 9), (12, 8), (6, 14), (5, 15))
HISTORIES = (
    (((0,), (0,)), ((0,), (0,))),
    (((1,), (1,)), ((0, 1), (1,))),
    (((0, 1), (1,)), ((1,), (0,))),
    (((0, 1), (0,)), ((0, 1), (0,))),
)
STAGES = ("sensitivity", "specificity", "omission", "introduction")
MASKS = (("mnar", (0.08, 0.22)), ("mar", (0.05, 0.20)))
SHOCK = (0.1, 0.25)
ANCHOR = {"row": 5, "field": 0, "earlier": 10}
type Key = tuple[int, str, int, int, int]
type Rates = tuple[float, ...]
type Shapes = tuple[tuple[int, int], ...]
type Endpoints = dict[str, list[bool]]
type Pair = tuple[float, float]


@dataclass(frozen=True)
class Case:
    """The audit, measurements and scoring sidecars never share a wire."""

    audit: dict
    rows: list[dict]
    outcomes: Endpoints
    audit_keys: frozenset[Key]
    test_keys: frozenset[Key]


def _draw(rng: random.Random, shapes: Shapes) -> Rates:
    return tuple(rng.betavariate(a, b) for a, b in shapes)


def _audit(k: int, g: int, rng: random.Random) -> tuple[dict, frozenset[Key]]:
    prior = [
        {"weight": 0.5, "stages": [{"alpha": a, "beta": b} for a, b in shapes]}
        for shapes in CLEAN
    ]
    group = []
    keys = set()
    for source in range(2):
        for field in range(2):
            s, c, o, i = _draw(rng, CLEAN[g])
            detected = omitted = rejected = introduced = 0
            for member in (True, False):
                for _ in range(16):
                    unit = len(keys)
                    keys.add((k, "audit", source, unit % 6, unit))
                    if member:
                        if rng.random() < s:
                            detected += 1
                            omitted += int(rng.random() < o)
                    elif rng.random() < c:
                        rejected += 1
                        introduced += int(rng.random() < i)
            group.append(
                {
                    "source": source,
                    "field": field,
                    "epoch": 0,
                    "degraded": False,
                    "evidence": {
                        "kind": "audited",
                        "members": 16,
                        "detected": detected,
                        "omitted": omitted,
                        "nonmembers": 16,
                        "rejected": rejected,
                        "introduced": introduced,
                    },
                }
            )
    return {"prior": prior, "group": group}, frozenset(keys)


def _report(
    rng: random.Random, truth: tuple[int, ...], field: int, context: bool, rates: Rates
) -> list[int] | None:
    missing = MASKS[field][1][int(context if field else len(truth) > 1)]
    if rng.random() < missing:
        return None
    s, c, o, i = rates
    observed = []
    for value in (0, 1):
        if value in truth:
            included = rng.random() < s and rng.random() >= o
        else:
            included = rng.random() >= c or rng.random() < i
        if included:
            observed.append(value)
    return observed


def generate(k: int) -> Case:
    """Draw one paired experiment with distinct, locally remapped instruments."""
    if type(k) is not int or not 0 <= k < PANELS:
        raise ValueError("unregistered panel")
    hyper, audit, local, partition, history, report = (
        random.Random(f"T3/{SEED}/{k}/{purpose}")
        for purpose in ("hyper", "audit", "local", "partition", "history", "report")
    )
    g = hyper.randrange(2)
    design, audit_keys = _audit(k, g, audit)
    sources = (2, 3)
    if {key[2] for key in audit_keys}.intersection(sources) or max(
        key[3] for key in audit_keys
    ) >= 10:
        raise ValueError("cohort overlap")
    rates = {
        (s, j, b): _draw(local, shapes)
        for s in sources
        for j in range(2)
        for b, shapes in enumerate((CLEAN[g], DEGRADED))
    }
    groups: list[int] = []
    histories = []
    for i in range(N):
        ticket = partition.randrange(N + i)
        if ticket < N:
            groups.append(len(histories))
            histories.append(history.randrange(4))
        else:
            groups.append(groups[ticket - N])
    rows = []
    test_keys = set()
    for i, group in enumerate(groups):
        source = sources[i % 2]
        valid = 10 + i
        test_keys.add((k, "test", source, valid, group))
        context = report.random() < 0.5
        degraded = int(report.random() < SHOCK[i % 2])
        values = HISTORIES[histories[group]][int(valid >= 13)]
        fields = [
            _report(report, truth, j, context, rates[source, j, degraded])
            for j, truth in enumerate(values)
        ]
        rows.append(
            {
                "source": sources.index(source),
                "valid_at": valid,
                "observed_at": valid + 1,
                "recorded_at": valid + 2,
                "context": context,
                "reports": fields,
            }
        )
    if (
        len(audit_keys) != 128
        or len(test_keys) != N
        or not audit_keys.isdisjoint(test_keys)
    ):
        raise ValueError("invalid cohort")
    before, after = HISTORIES[histories[groups[5]]]
    outcomes = {
        "links": [groups[a] == groups[b] for a, b in QUERIES],
        "multiple": [len(after[0]) > 1],
        "changed": [before[0] != after[0]],
    }
    checked = rows[5]["reports"][0]
    if checked is not None:
        outcomes["disagrees"] = [tuple(checked) != after[0]]
    return Case(design, rows, outcomes, audit_keys, frozenset(test_keys))


def _encode(data: dict, limit: int) -> str:
    text = json.dumps(data, allow_nan=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > limit:
        raise ValueError("wire limit")
    return text


def _unique(items: list[tuple[str, object]]) -> dict:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("ambiguous response")
    return result


def _decode(raw: str, limit: int) -> dict:
    if len(raw.encode("utf-8")) > limit:
        raise ValueError("response limit")
    result = json.loads(raw, object_pairs_hook=_unique)
    if type(result) is not dict:
        raise ValueError("expected named result")
    return result


def _number(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _simplex(values: list[float] | tuple[float, ...], n: int) -> bool:
    return (
        len(values) == n
        and all(_number(w) and 0 < w <= 1 for w in values)
        and abs(math.fsum(values) - 1) <= 1e-12
    )


def _counts(e: dict) -> tuple[tuple[int, int], ...]:
    if e == {"kind": "reports_only"}:
        return ()
    if e["kind"] != "audited":
        raise ValueError("unknown audit type")
    return (
        (e["detected"], e["members"]),
        (e["rejected"], e["nonmembers"]),
        (e["omitted"], e["detected"]),
        (e["introduced"], e["rejected"]),
    )


def _stratum(
    stages: list[dict], counts: tuple[tuple[int, int], ...], weights: Pair
) -> None:
    if type(stages) is not list or len(stages) != 4:
        raise ValueError("stage shape")
    for j, stage in enumerate(stages):
        if not counts or counts[j][1] == 0:
            status = "no_trials" if counts else "unidentified"
            if stage != {"status": status}:
                raise ValueError("unaudited estimate")
            continue
        y, n = counts[j]
        if (
            type(stage) is not dict
            or set(stage) != {"status", "trials", "mean", "variance"}
            or stage["status"] != "audited"
            or type(stage["trials"]) is not int
            or stage["trials"] != n
        ):
            raise ValueError("mismatched stage")
        # Independent second moment check includes between-state variation.
        first = second = 0.0
        for w, shapes in zip(weights, CLEAN, strict=True):
            a, b = shapes[j]
            first += w * (a + y) / (a + b + n)
            second += w * ((a + y) * (a + y + 1)) / ((a + b + n) * (a + b + n + 1))
        if (
            not _number(stage["mean"])
            or not _number(stage["variance"])
            or abs(stage["mean"] - first) >= TOL
            or abs(stage["variance"] - (second - first * first)) >= TOL
        ):
            raise ValueError("inconsistent audit moment")


def calibrate(data: dict) -> tuple[Pair, float, int]:
    """Only verified shared weights will enter a new measurement projection."""
    result = _decode(licorne.general_truth_calibrate_v1(_encode(data, CAP)), CAP)
    if (
        set(result) != {"origin", "publishable", "abstain", "weights", "strata"}
        or result["origin"] != "stage_audit_v1"
        or result["publishable"] is not False
        or result["abstain"] is not True
        or type(result["weights"]) is not list
        or not _simplex(result["weights"], 2)
        or type(result["strata"]) is not list
        or len(result["strata"]) != 4
    ):
        raise ValueError("invalid calibration response")
    w0, w1 = result["weights"]
    weights = (w0, w1)
    logs = [math.log(0.5)] * 2
    trials = 0
    for row, status in zip(data["group"], result["strata"], strict=True):
        counts = _counts(row["evidence"])
        trials += sum(n for _, n in counts)
        _stratum(status, counts, weights)
        for g, shapes in enumerate(CLEAN):
            for (a, b), (y, n) in zip(shapes, counts):
                logs[g] += float(betaln(a + y, b + n - y) - betaln(a, b))
    terms = [math.exp(x - max(logs)) for x in logs]
    total = math.fsum(terms)
    error = max(abs(w - x / total) for w, x in zip(weights, terms, strict=True))
    if trials > 256 or not error < TOL:
        raise ValueError("invalid audit weight")
    return weights, error, trials


def _channel(shapes: Shapes, field: int) -> dict:
    kind, rates = MASKS[field]
    means = {stage: a / (a + b) for stage, (a, b) in zip(STAGES, shapes, strict=True)}
    return {**means, "missing": {"kind": kind, "rates": list(rates)}}


def _regime(g: int) -> dict:
    sources = []
    for shock in SHOCK:
        sources.append(
            [
                {
                    "since": 10,
                    "shock": shock,
                    "clean": [_channel(CLEAN[g], j) for j in range(2)],
                    "degraded": [_channel(DEGRADED, j) for j in range(2)],
                }
            ]
        )
    return {"weight": 0.5, "prior": [0.25] * 4, "features": [], "sources": sources}


def requests(rows: list[dict], weights: Pair) -> tuple[dict, dict]:
    """Build paired inputs from measured rows alone. No hidden state is accepted."""
    if len(rows) != N or not _simplex(weights, 2):
        raise ValueError("invalid transfer")
    for i, row in enumerate(rows):
        if (
            set(row)
            != {
                "source",
                "valid_at",
                "observed_at",
                "recorded_at",
                "context",
                "reports",
            }
            or type(row["context"]) is not bool
            or type(row["reports"]) is not list
            or len(row["reports"]) != 2
            or row["source"] != i % 2
            or row["valid_at"] != 10 + i
            or row["observed_at"] != 11 + i
            or row["recorded_at"] != 12 + i
            or any(x not in (None, [], [0], [1], [0, 1]) for x in row["reports"])
        ):
            raise ValueError("invalid measurement")
    states = [
        {
            "versions": [
                {"since": since, "values": [list(members) for members in version]}
                for since, version in zip((10, 13), state, strict=True)
            ]
        }
        for state in HISTORIES
    ]
    data = {
        "version": "set_trajectory_v1",
        "known_at": 18,
        "domains": [2, 2],
        "classes": [0, 1, 0, 1],
        "states": states,
        "scenarios": [_regime(0), _regime(1)],
        "rows": deepcopy(rows),
    }
    baseline = {
        "projection": data,
        "selection": {"profile": "custom_partition_model", "prior": dict(PRIORS[2])},
        "budget": {
            "chains": 4,
            "burn": 512,
            "draws": 1024,
            "bytes": 536870912,
            "work": 100_000_000_000,
            "seed": SEED,
        },
        "guides": [],
        "queries": list(QUERIES),
        "anchor": dict(ANCHOR),
    }
    transfer = deepcopy(baseline)
    for scenario, value in zip(
        transfer["projection"]["scenarios"], weights, strict=True
    ):
        scenario["weight"] = value
    check = deepcopy(transfer)
    for scenario in check["projection"]["scenarios"]:
        scenario["weight"] = 0.5
    if check != baseline:
        raise ValueError("inconsistent comparison")
    return baseline, transfer


def _tails(values: Pair | list[float]) -> bool:
    return (
        len(values) == 2
        and all(_number(p) and 0 <= p <= 1 for p in values)
        and abs(math.fsum(values) - 1.0) < TOL
    )


def solve(data: dict, errors: dict[str, float] | None = None) -> dict:
    """The exhaustive oracle path makes exactly one typed Rust call."""
    if data["anchor"] != ANCHOR or data["queries"] != QUERIES:
        raise ValueError("unexpected endpoints")
    encoded = _encode(data, 16 << 20)
    if errors is None:
        result = _decode(licorne.general_truth_v1(encoded), 256 << 20)
    else:
        result = exhaustive(data, errors)
    if (
        result["abstain"] is not True
        or result["publishable"] is not False
        or result["method"] != "exact"
        or result["origin"] != "set_trajectory_v1"
        or result["known_at"] != 18
        or result["scenario_count"] != 2
        or result["scenarios"] != []
        or len(result["worlds"]) != 203
        or not _simplex(result["masses"], 203)
        or len(result["probabilities"]) != 15
        or len(result["complements"]) != 15
        or not all(
            _tails(pair)
            for pair in zip(result["probabilities"], result["complements"], strict=True)
        )
        or not 0 < result["work"] <= data["budget"]["work"]
        or not 0 < result["bytes"] <= data["budget"]["bytes"]
    ):
        raise ValueError("unsupported exact report")
    anchor = result["anchor"]
    checked = data["projection"]["rows"][5]["reports"][0]
    if (
        len(anchor["membership"]) != 2
        or not all(_tails(p) for p in anchor["membership"])
        or not _tails(anchor["changed"])
        or not _tails(anchor["multiple"])
        or (checked is None) != (anchor["disagrees"] is None)
        or (checked is not None and not _tails(anchor["disagrees"]))
        or (checked == [] and anchor["disagrees"] != [1.0, 0.0])
        or not _simplex([math.exp(v) for v in anchor["log_states"]], 4)
    ):
        raise ValueError("invalid anchor")
    return result


@dataclass(frozen=True)
class Panel:
    """Scores averaged within a single independent panel."""

    trials: int
    positive: int
    forecast: float
    brier: float
    loss: float
    impossible: int


def score(events: list[bool], predictions: list[Pair]) -> Panel:
    """Use direct disjoint tails. A zero realized probability is retained."""
    if (
        not events
        or len(events) != len(predictions)
        or not all(_tails(p) for p in predictions)
    ):
        raise ValueError("incomplete prediction")
    realized = [
        yes if y else no for y, (yes, no) in zip(events, predictions, strict=True)
    ]
    false = [no if y else yes for y, (yes, no) in zip(events, predictions, strict=True)]
    bad = realized.count(0.0)
    return Panel(
        len(events),
        sum(events),
        fmean(p for p, _ in predictions),
        fmean(x * x for x in false),
        math.inf if bad else fmean(-math.log(p) for p in realized),
        bad,
    )


def statistics(samples: list[float]) -> dict:
    """Descriptive Student intervals over independent panel means."""
    if not samples:
        return {"mean": None, "ci95": None, "status": "no_trials"}
    if not all(math.isfinite(x) for x in samples):
        return {"mean": None, "ci95": None, "status": "infinite"}
    mean = fmean(samples)
    if len(samples) < 2:
        return {"mean": mean, "ci95": None, "status": "singleton"}
    sd = stdev(samples)
    if sd == 0:
        return {"mean": mean, "ci95": None, "status": "constant"}
    half = float(student.ppf(0.975, len(samples) - 1)) * sd / math.sqrt(len(samples))
    return {
        "mean": mean,
        "sd": sd,
        "ci95": [mean - half, mean + half],
        "status": "estimated",
    }


def _summarize(pairs: list[tuple[Panel, Panel]]) -> dict:
    first = [x for x, _ in pairs]
    second = [x for _, x in pairs]
    result = {
        "panels": len(pairs),
        "trials": sum(x.trials for x in first),
        "positive": sum(x.positive for x in first),
        "impossible": {
            "baseline": sum(x.impossible for x in first),
            "transfer": sum(x.impossible for x in second),
        },
    }
    for metric in ("forecast", "brier", "loss"):
        values = [getattr(x, metric) for x in first]
        updated = [getattr(x, metric) for x in second]
        result["log_loss" if metric == "loss" else metric] = {
            "baseline": statistics(values),
            "transfer": statistics(updated),
            "transfer_minus_baseline": statistics(
                [b - a for a, b in zip(values, updated, strict=True)]
            ),
        }
    return result


def _endpoints(report: dict) -> dict[str, list[Pair]]:
    values = {
        "links": list(zip(report["probabilities"], report["complements"], strict=True))
    }
    for key in ("multiple", "changed", "disagrees"):
        p = report["anchor"][key]
        if p is not None:
            values[key] = [(p[0], p[1])]
    return values


def run() -> dict:
    """Time the 1,000 audit and 2,000 solve design without fixture retries."""
    start = perf_counter()
    results: dict[str, list[tuple[Panel, Panel]]] = {
        name: [] for name in ("links", "multiple", "changed", "disagrees")
    }
    errors: dict[str, float] = {}
    max_trials = trials = missing = empty = ties = 0
    weight_error = 0.0
    for k in range(PANELS):
        case = generate(k)
        weights, error, count = calibrate(case.audit)
        trials += count
        max_trials = max(max_trials, count)
        weight_error = max(weight_error, error)
        paired = requests(case.rows, weights)
        check = errors if k in (0, PANELS - 1) else None
        a, b = (solve(request, check) for request in paired)
        ties += sum(int(x["anchor"]["observational_tie"]) for x in (a, b))
        first, second = _endpoints(a), _endpoints(b)
        if first.keys() != second.keys() or first.keys() != case.outcomes.keys():
            raise ValueError("unmatched endpoints")
        for key, events in case.outcomes.items():
            results[key].append((score(events, first[key]), score(events, second[key])))
        missing += int(case.rows[5]["reports"][0] is None)
        empty += int(case.rows[5]["reports"][0] == [])
        if perf_counter() - start > 600:
            raise TimeoutError("transfer time budget")
    endpoints = {name: _summarize(pairs) for name, pairs in results.items()}
    for key, result in endpoints.items():
        expected = PANELS - missing if key == "disagrees" else PANELS
        if result["panels"] != expected or result["trials"] != expected * (
            15 if key == "links" else 1
        ):
            raise ValueError("incomplete evaluation")
    elapsed = perf_counter() - start
    if elapsed > 600 or not errors or max(errors.values()) >= TOL:
        raise ValueError("failed controls")
    return {
        "status": "computed",
        "protocol": "T3_transfer",
        "eligible": False,
        "abstain": True,
        "publication": False,
        "seed": SEED,
        "panels": PANELS,
        "audits": PANELS,
        "solves": 2 * PANELS,
        "seconds": elapsed,
        "stage_trials": trials,
        "max_stage_trials": max_trials,
        "max_stage_updates": 2 * max_trials,
        "conditional_mean_approximation": True,
        "training_on_test": False,
        "missing_anchor": missing,
        "empty_anchor": empty,
        "observational_ties": ties,
        "max_weight_error": weight_error,
        "max_oracle_errors": errors,
        "endpoints": endpoints,
    }


def main() -> None:
    """Emit one finite private summary, withholding incomplete results."""
    try:
        if (
            len(sys.argv) != 1
            or sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 13)
        ):
            raise ValueError("unregistered transfer runtime")
        output = _encode(run(), (256 << 10) - 2)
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
            '{"protocol":"T3_transfer","status":"refused","eligible":false,"abstain":true,"publication":false}',
            flush=True,
        )
        raise SystemExit(1) from None
    print(output)


if __name__ == "__main__":
    main()
