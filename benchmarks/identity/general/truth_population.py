"""Private pooled and per-chain coassignment metrics on the frozen T1 populations."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from time import perf_counter

import licorne

from . import truth_scale as t1
from .methods import PRIORS
from .scale import limits, usage
from .truth_ceiling import bound
from .truth_overlap import summarize

DENOMINATORS = {
    504: (51040, 92, 0, 16744, 58880),
    864: (51040, 272, 0, 147424, 174080),
    4096: (306240, 1088, 1536000, 2365312, 4177920),
}
STRATA = (
    "true_long",
    "true_short",
    "false_long_long",
    "false_short_short",
    "false_long_short",
)
REGISTERED = {
    "mep": {"family": "mep-v1", "lambda_ppm": 1000000, "discount_ppm": 0},
    "dp": {"family": "ep-v1", "theta_ppm": 1000000, "discount_ppm": 0},
}
LIMITS = {
    "chains": 4,
    "burn": 512,
    "draws": 1024,
    "bytes": 536870912,
    "work": 100000000000,
    "seed": 20270111,
}
DRAWS = 4096


def _wire(data: object) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(request: dict) -> str:
    """Bind the complete synthetic solver request except its sole intervention."""
    payload = {k: v for k, v in request.items() if k != "selection"}
    return hashlib.sha256(_wire(payload).encode("utf-8")).hexdigest()


def _pairs(values: list[tuple[int, int]], size: int, n: int) -> None:
    if len(values) != size:
        raise ValueError("pair count")
    previous = (-1, -1)
    for i, j in values:
        if (
            type(i) is not int
            or type(j) is not int
            or not 0 <= i < j < n
            or (i, j) <= previous
        ):
            raise ValueError("pair order")
        previous = (i, j)


def validate_request(request: t1.Request, arm: str) -> None:
    """Independently verify the selection deliberately omitted from the digest."""
    if arm not in REGISTERED or set(request) != {
        "selection",
        "projection",
        "anchor",
        "guides",
        "queries",
        "budget",
    }:
        raise ValueError("unknown arm")
    expected = {"profile": "custom_partition_model", "prior": REGISTERED[arm]}
    if _wire(request["selection"]) != _wire(expected) or _wire(
        request["budget"]
    ) != _wire(LIMITS):
        raise ValueError("unexpected selection or budget")
    projection = request["projection"]
    rows = projection["rows"]
    n = len(rows)
    t1.reservation(n)
    if (
        set(projection)
        != {"version", "known_at", "domains", "classes", "states", "scenarios", "rows"}
        or projection["version"] != "set_trajectory_v1"
        or projection["known_at"] != 330
        or projection["domains"] != [2] * 16
        or projection["classes"] != [0, 0, 1, 1]
        or len(projection["states"]) != 4
        or len(projection["scenarios"]) != 2
    ):
        raise ValueError("unregistered design")
    anchor = None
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
            or type(row["source"]) is not int
            or not 0 <= row["source"] < 16
            or type(row["context"]) is not bool
            or len(row["reports"]) != 16
        ):
            raise ValueError("unexpected measurement")
        if anchor is None and row["valid_at"] >= 161 and row["reports"][0] is not None:
            anchor = i
    if anchor is None or _wire(request["anchor"]) != _wire(
        {"row": anchor, "field": 0, "earlier": 1}
    ):
        raise ValueError("anchor selection")
    count = 200000 if n == 4096 else 8000
    _pairs(request["guides"], count, n)
    _pairs(request["queries"], 16, n)
    if request["queries"] != request["guides"][:: count // 16]:
        raise ValueError("query selection")


def prepare(data: t1.Projection, arm: str) -> t1.Request:
    """Only the measured projection enters the T1 preparation and prior choice."""
    request = t1.prepare(data)
    if arm == "dp":
        request["selection"] = {
            "profile": "custom_partition_model",
            "prior": dict(PRIORS[0]),
        }
    validate_request(request, arm)
    return request


def _finite(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def validate_report(report: dict, n: int) -> None:
    """Verify T1 provenance flags, shape and chain-major empirical weights.

    The subsequent sparse scorer checks every world label for integer
    type and canonical first-occurrence order before counting overlaps.
    """
    t1._check(report, n)
    if (
        type(report["scenario_count"]) is not int
        or type(report["known_at"]) is not int
        or type(report["work"]) is not int
        or type(report["bytes"]) is not int
        or len(report["masses"]) != DRAWS
        or any(type(w) is not float or w != 1 / DRAWS for w in report["masses"])
        or any(type(k) is not int or k not in (0, 1) for k in report["scenarios"])
    ):
        raise ValueError("invalid joint draws")
    if len(report["probabilities"]) != 16 or len(report["complements"]) != 16:
        raise ValueError("missing monitored events")
    for p, q in zip(report["probabilities"], report["complements"], strict=True):
        if not (
            _finite(p)
            and _finite(q)
            and 0 < p <= 1
            and 0 < q <= 1
            and abs(p + q - 1) < 1e-10
        ):
            raise ValueError("invalid monitored probability")


def _equal(value: object, expected: float | None) -> None:
    if expected is None:
        if value is not None:
            raise ValueError("undefined rate")
    elif not _finite(value) or abs(float(value) - expected) > 1e-12:
        raise ValueError("invalid aggregate")


def _counts(summary: dict, n: int, draws: int) -> tuple[int, ...]:
    fixed = DENOMINATORS[n]
    if set(summary) != {
        *STRATA,
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "binder",
    }:
        raise ValueError("unexpected contingency keys")
    counts = []
    for name, pairs in zip(STRATA, fixed, strict=True):
        entry = summary[name]
        if (
            set(entry) != {"pairs", "mean", "rate"}
            or type(entry["pairs"]) is not int
            or entry["pairs"] != pairs
            or not _finite(entry["mean"])
        ):
            raise ValueError("invalid stratum")
        total = entry["mean"] * draws
        if not 0 <= total <= pairs * draws or int(total) != total:
            raise ValueError("nonintegral count")
        counts.append(int(total))
        _equal(entry["rate"], entry["mean"] / pairs if pairs else None)
    a, b, c, d, e = counts
    tp = (a + b) / draws
    fp = (c + d + e) / draws
    positive = sum(fixed[:2])
    negative = sum(fixed[2:])
    if positive + negative != math.comb(n, 2):
        raise ValueError("invalid universe")
    fn = positive - tp
    for name, value in (
        ("tp", tp),
        ("fp", fp),
        ("fn", fn),
        ("tn", negative - fp),
        ("precision", tp / (tp + fp) if tp + fp else None),
        ("recall", tp / positive),
        ("binder", (fn + fp) / (positive + negative)),
    ):
        _equal(summary[name], value)
    return tuple(counts)


def reconcile(results: dict, n: int) -> None:
    """Reconstruct exact integer totals including the 34-billion-pair frame."""
    if set(results) != {"global", "chains"} or len(results["chains"]) != 4:
        raise ValueError("missing chain")
    chains = [_counts(row, n, 1024) for row in results["chains"]]
    pooled = _counts(results["global"], n, DRAWS)
    if pooled != tuple(map(sum, zip(*chains, strict=True))):
        raise ValueError("unreconciled chains")


def envelope(result: dict) -> str:
    """The aggregate cannot make an eligibility or publication claim."""
    line = _wire(
        result
        | {
            "protocol": "T4_population",
            "eligible": False,
            "abstain": True,
            "publication": False,
        }
    )
    if len(line.encode("utf-8")) + 1 >= 256 << 10:
        raise ValueError("aggregate limit")
    return line


def _worker() -> dict:
    raw = limits()
    return {
        k: raw[k]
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


def run(n: int, arm: str) -> dict:
    """Run one frozen arm. Reject any inconsistent or incomplete execution."""
    start = perf_counter()
    if arm not in REGISTERED:
        raise ValueError("unknown arm")
    worker = _worker()
    data, labels = t1.sample(n)
    request = prepare(data, arm)
    digest = fingerprint(request)
    ceiling = bound(request["projection"], request["selection"])
    if (
        set(ceiling) != {"theta", "minimum_mass", "link_ceiling"}
        or not all(_finite(value) for value in ceiling.values())
        or ceiling["theta"] != (n if arm == "mep" else 1)
        or not 0 < ceiling["minimum_mass"] <= 1
        or not 0 < ceiling["link_ceiling"] < 1
    ):
        raise ValueError("invalid ceiling")
    _equal(
        ceiling["link_ceiling"], 1 / (1 + ceiling["theta"] * ceiling["minimum_mass"])
    )
    encoded = _wire(request)
    if not encoded.isascii() or len(encoded) > 16 << 20:
        raise ValueError("input budget")
    prepared = perf_counter()
    response = licorne.general_truth_v1(encoded)
    if not response.isascii() or len(response) > 256 << 20:
        raise ValueError("response budget")
    report = json.loads(response)
    validate_report(report, n)
    inferred = perf_counter()
    # Scoring only. Neither simulation keys nor any statistic derived
    # from them can affect prior choice, guide construction or inference.
    overlap = summarize(labels, report["worlds"], chains=4)
    reconcile(overlap, n)
    counted = perf_counter()
    diagnostics = t1._diagnostics(report, request["queries"])
    if (
        diagnostics["unmonitored"] != 0
        or diagnostics["monitored"] != 21
        or diagnostics["status"] not in ("passed", "indeterminate")
    ):
        raise ValueError("incomplete diagnostics")
    evaluated = perf_counter()
    result = {
        "status": "computed",
        "arm": arm,
        "n": n,
        "selection": request["selection"],
        "input_sha256": digest,
        "bound": ceiling,
        "worker": worker,
        "budget": request["budget"],
        "guides": len(request["guides"]),
        "queries": len(request["queries"]),
        "draws": DRAWS,
        "method": report["method"],
        "reservation": [report["work"], report["bytes"]],
        "codec_bytes": {"input": len(encoded), "output": len(response)},
        "diagnostics": diagnostics,
        "overlap": overlap,
        "seconds": {
            "prepare_and_encode": prepared - start,
            "inference_and_decode": inferred - prepared,
            "contingency": counted - inferred,
            "diagnostics": evaluated - counted,
            "total": evaluated - start,
        },
        "usage": usage(),
        "reference_pass": False,
    }
    # Include one complete output serialization and memory high-water mark
    # before finalizing the elapsed time. The CLI then emits the same schema.
    envelope(result)
    stats = usage()
    elapsed = perf_counter() - start
    result["seconds"]["total"] = elapsed
    result["usage"] = stats
    result["reference_pass"] = bool(
        worker["verified"] and elapsed <= 1800 and stats["max_rss_kib"] <= 16 << 20
    )
    return result


def main() -> None:
    """Report one aggregate or a sanitized refusal. Never retry another arm."""
    n = arm = None
    try:
        if (
            len(sys.argv) != 3
            or sys.argv[1] not in {str(k) for k in DENOMINATORS}
            or sys.argv[2] not in REGISTERED
        ):
            raise ValueError("unregistered workload")
        n = int(sys.argv[1])
        arm = sys.argv[2]
        line = envelope(run(n, arm))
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
            envelope(
                {"status": "refused", "n": n, "arm": arm, "reference_pass": False}
            ),
            flush=True,
        )
        raise SystemExit(1) from None
    print(line)


if __name__ == "__main__":
    main()
