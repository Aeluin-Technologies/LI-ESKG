"""Private I1 sampler monitors and finite-sample checks on exact control laws."""

import math
from time import perf_counter

import numpy as np
from scipy.stats import binom, nbinom

from .independent import DRAWS, RUNS, simulate
from .methods import solve
from .pair_diagnostics import EXTREMA
from .posterior import diagnose, tails

FAMILY = 2 * RUNS * (66 + 66 + 2 + 1)
LIMIT = 0.05 / FAMILY


def discrete(law, count) -> np.ndarray:
    """Twice the smaller inclusive tail, conservative for discrete laws."""
    return np.minimum(
        1.0, 2 * np.minimum(law.cdf(count), law.sf(np.asarray(count) - 1))
    )


def _screen(values: np.ndarray) -> dict:
    if not np.all((values >= 0) & (values <= 1)):
        raise ArithmeticError("invalid probability bound")
    return {
        "size": int(values.size),
        "failed": int(np.sum(values <= LIMIT)),
        "minimum": float(values.min()),
    }


def audit(
    raw: dict, empirical: np.ndarray, conditional: np.ndarray, truth: dict
) -> dict:
    """One family. Each complementary pair contributes a single bounded event."""
    p = np.asarray(truth["probabilities"])
    rate = math.exp(truth["log_evidence"] - raw["log_bound"])
    if not 0 < rate <= 1 or not p.shape == empirical.shape == conditional.shape == (
        66,
    ):
        raise ArithmeticError("invalid I1 comparison")
    return {
        "rate": rate,
        "empirical": _screen(discrete(binom(DRAWS, p), np.rint(empirical * DRAWS))),
        "scenario": _screen(
            discrete(
                binom(DRAWS, truth["scenarios"]),
                np.bincount(raw["scenarios"], minlength=2),
            )
        ),
        "stopping": _screen(discrete(nbinom(DRAWS, rate), raw["attempts"] - DRAWS)),
        "conditional": _screen(
            np.minimum(1.0, 2 * np.exp(-2 * DRAWS * (conditional - p) ** 2))
        ),
    }


def monitor(report: dict, queries: list) -> dict:
    gate = diagnose(report, queries, 4, range(4), range(4, len(queries)))
    if gate["publication"] or "metrics" not in gate or gate["unmonitored"] != 0:
        raise ArithmeticError("invalid trace contract")
    items = list(gate["metrics"].values())
    if len(items) != 3 + len(queries) + (
        report["scenario_count"] if report["scenario_count"] > 1 else 0
    ):
        raise ArithmeticError("missing traces")
    return {
        "status": gate["status"],
        "empirical_gap": gate["empirical_gap"],
        "conditional_gap": gate["conditional_gap"],
        "passed": sum(bool(v["valid"]) for v in items),
        **{
            k: sum(v["reason"] == k for v in items)
            for k in ("constant", "threshold", "undefined")
        },
        **{
            key: op(
                (v[key] for v in items if key in v and (key != "mcse" or "limit" in v)),
                default=None,
            )
            for key, op in EXTREMA.items()
        },
    }


def run(data: dict, method: str, truth: dict | None = None) -> dict:
    """Release every raw run before invoking the next method."""
    start = perf_counter()
    direct = method == "direct"
    try:
        if direct:
            report, series = simulate(data)
        else:
            report = solve(data | {"method": method})
            if (
                report["origin"] != "typed_research"
                or report["publishable"] is not False
            ):
                raise ArithmeticError("unexpected authority")
    except ValueError as exc:
        failure = {
            "independent attempts exhausted": "exhausted",
            "independent numerical failure": "numeric",
        }.get(str(exc))
        if failure is None or not direct:
            raise
        return {"failure": failure, "sampler_seconds": perf_counter() - start}
    inferred = perf_counter()
    if len(report["worlds"]) != DRAWS or report["scenario_count"] != len(
        data["projection"]["scenarios"]
    ):
        raise ArithmeticError("invalid sample")
    diagnostics = monitor(report, data["queries"])
    empirical = np.array(tails(report, data["queries"]))
    conditional = np.array([report["probabilities"], report["complements"]])
    result = {
        "diagnostics": diagnostics,
        "empirical": empirical,
        "conditional": conditional,
        "work": report["work"],
        "bytes": report["bytes"],
    }
    if direct:
        result.update(
            attempts=report["attempts"],
            generated=report["generated"],
            empirical_se=float(
                np.sqrt((empirical[0] * empirical[1]).max() / (DRAWS - 1))
            ),
            conditional_se=float(series.std(axis=0, ddof=1).max() / math.sqrt(DRAWS)),
        )
        if truth is not None:
            result["audit"] = audit(report, empirical[0], conditional[0], truth)
    result.update(
        sampler_seconds=inferred - start, diagnostic_seconds=perf_counter() - inferred
    )
    return result
