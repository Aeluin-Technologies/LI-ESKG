"""T5 global table refresh on the exact archived T4 workloads."""

from __future__ import annotations

import json
import math
import sys
from time import perf_counter

import licorne

from . import truth_population as t4
from . import truth_scale as t1
from .scale import usage
from .truth_ceiling import bound
from .truth_overlap import Comparison, summarize

# Both T4 arms at each size share this commitment. The registered
# selection is deliberately outside it and checked independently.
ARCHIVE = {
    504: "a5af3760e013ce25174b019d935572963f622edbb45ee1db1a568d0e387a3da6",
    864: "65aa7408a44d7f9c3fda0212b1541594d28213b2f6c3fb4ac75c00b08403c722",
    4096: "5bd03f2176bb4a2a0567c4070fd5d1aab23e2dadb621010041a5a18d09df0175",
}


def archived_input(request: t1.Request, n: int, arm: str) -> str:
    """Withhold execution if any shared measurement or run setting changed."""
    t4.validate_request(request, arm)
    digest = t4.fingerprint(request)
    if (
        type(n) is not int
        or len(request["projection"]["rows"]) != n
        or digest != ARCHIVE.get(n)
    ):
        raise ValueError("unmatched T4 workload")
    return digest


def _tails(values: list[float], positive: bool = False) -> bool:
    return (
        len(values) == 2
        and all(
            t4._finite(x) and 0 <= x <= 1 and (not positive or x > 0) for x in values
        )
        and abs(math.fsum(values) - 1) < 1e-10
    )


def validate_report(report: dict, n: int) -> None:
    """Check the method-specific receipt fields and all empirical weights.

    The private solver owns work accounting. T4's indexed reservation
    does not apply to a sweep that resamples the tables.
    """
    if (
        report["origin"] != "set_trajectory_reseat_v1"
        or report["method"] != "trajectory_reseat"
        or report["publishable"] is not False
        or report["abstain"] is not True
        or type(report["known_at"]) is not int
        or report["known_at"] != t1.CUT
        or type(report["scenario_count"]) is not int
        or report["scenario_count"] != t1.REGIMES
        or report.get("log_evidence") is not None
        or "reference" in report
    ):
        raise ValueError("unexpected T5 result")
    for key in ("bytes", "work"):
        amount = report[key]
        if type(amount) is not int or not 0 < amount <= t4.LIMITS[key]:
            raise ValueError("invalid T5 reservation")
    if (
        type(n) is not int
        or n not in ARCHIVE
        or any(
            type(report[key]) is not list or len(report[key]) != t4.DRAWS
            for key in ("worlds", "log_weights", "masses", "scenarios")
        )
        or any(type(row) is not list or len(row) != n for row in report["worlds"])
        or any(type(x) is not float or x != 1 / t4.DRAWS for x in report["masses"])
        or any(type(s) is not int or s not in (0, 1) for s in report["scenarios"])
        or not all(t4._finite(x) for x in report["log_weights"])
        or not t4._finite(report["max_gap"])
        or not 0 <= report["max_gap"] <= 1
    ):
        raise ValueError("invalid joint draws")
    yes, no = report["probabilities"], report["complements"]
    if (
        len(yes) != 16
        or len(no) != 16
        or not all(_tails([p, q], True) for p, q in zip(yes, no, strict=True))
    ):
        raise ValueError("invalid conditional tails")
    anchor = report["anchor"]
    logs = anchor["log_states"]
    if (
        len(logs) != 4
        or not all(t4._finite(x) for x in logs)
        or abs(math.fsum(math.exp(x) for x in logs) - 1) >= 1e-10
        or type(anchor["observational_tie"]) is not bool
        or len(anchor["membership"]) != 2
        or anchor["disagrees"] is None
        or not all(
            _tails(p)
            for p in (
                *anchor["membership"],
                anchor["multiple"],
                anchor["changed"],
                anchor["disagrees"],
            )
        )
    ):
        raise ValueError("invalid private anchor")


def evaluate(labels: tuple[int, ...], report: dict) -> Comparison:
    """Validate canonical worlds during the same sparse pass used for scoring."""
    result = summarize(labels, report["worlds"], chains=t4.LIMITS["chains"])
    t4.reconcile(result, len(labels))
    return result


def envelope(result: dict) -> str:
    """Emit bounded aggregate data with an unconditional experiment veto."""
    line = t4._wire(
        result
        | {
            "protocol": "T5_reseating",
            "eligible": False,
            "abstain": True,
            "publication": False,
        }
    )
    if len(line.encode("utf-8")) + 1 >= 256 << 10:
        raise ValueError("aggregate limit")
    return line


def run(n: int, arm: str) -> dict:
    """Execute one T5 arm only. T4 numerical results remain external controls."""
    start = perf_counter()
    if arm not in t4.REGISTERED:
        raise ValueError("unsupported prior")
    worker = t4._worker()
    data, labels = t1.sample(n)
    request = t4.prepare(data, arm)
    digest = archived_input(request, n, arm)
    ceiling = bound(request["projection"], request["selection"])
    if (
        set(ceiling) != {"theta", "minimum_mass", "link_ceiling"}
        or not all(t4._finite(x) for x in ceiling.values())
        or ceiling["theta"] != (n if arm == "mep" else 1)
        or not 0 < ceiling["minimum_mass"] <= 1
        or not 0 < ceiling["link_ceiling"] < 1
    ):
        raise ValueError("invalid ceiling")
    t4._equal(
        ceiling["link_ceiling"], 1 / (1 + ceiling["theta"] * ceiling["minimum_mass"])
    )
    encoded = t4._wire(request)
    if not encoded.isascii() or len(encoded) > 16 << 20:
        raise ValueError("input limit")
    ready = perf_counter()
    raw = licorne.general_truth_reseat_v1(encoded)
    if not raw.isascii() or len(raw) > 256 << 20:
        raise ValueError("output limit")
    report = json.loads(raw)
    validate_report(report, n)
    peak = max(report["probabilities"])
    if peak > ceiling["link_ceiling"] + 1e-10:
        raise ArithmeticError("conditional ceiling violated")
    inferred = perf_counter()
    overlap = evaluate(labels, report)
    counted = perf_counter()
    diagnostics = t1._diagnostics(report, request["queries"])
    if (
        diagnostics["unmonitored"] != 0
        or diagnostics["monitored"] != 21
        or diagnostics["status"] not in ("passed", "indeterminate")
    ):
        raise ValueError("incomplete monitoring")
    evaluated = perf_counter()
    result = {
        "status": "computed",
        "arm": arm,
        "n": n,
        "selection": request["selection"],
        "input_sha256": digest,
        "bound": ceiling,
        "max_conditional": peak,
        "worker": worker,
        "budget": request["budget"],
        "guides": len(request["guides"]),
        "queries": len(request["queries"]),
        "draws": t4.DRAWS,
        "method": report["method"],
        "origin": report["origin"],
        "reservation": [report["work"], report["bytes"]],
        "codec_bytes": {"input": len(encoded), "output": len(raw)},
        "diagnostics": diagnostics,
        "overlap": overlap,
        "seconds": {
            "prepare_and_encode": ready - start,
            "inference_and_decode": inferred - ready,
            "contingency": counted - inferred,
            "diagnostics": evaluated - counted,
            "total": evaluated - start,
        },
        "usage": usage(),
        "reference_pass": False,
    }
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
    """Never retry another solver, roster or prior after a refusal."""
    n = arm = None
    try:
        if (
            len(sys.argv) != 3
            or sys.argv[1] not in {str(k) for k in ARCHIVE}
            or sys.argv[2] not in t4.REGISTERED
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
