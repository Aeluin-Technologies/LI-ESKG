"""T5 analytical checks of two zero-discount trajectory reseating targets."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from time import perf_counter

import licorne
import numpy as np
from scipy.special import gammaln, logsumexp, softmax

from . import truth_comparison as t2
from . import truth_methods as t1
from . import truth_oracle as typed
from .methods import PRIORS
from .test_truth import run
from .truth_ceiling import bound

N = t2.N
H = 4
S = 2
ANCHOR = 7
TOL = 1e-10


@dataclass(frozen=True)
class Point:
    """Exact observables shared between the two decompositions."""

    log_evidence: float
    scenarios: np.ndarray
    history: np.ndarray
    pairs: np.ndarray


def _admit(cases: list[dict], theta: float) -> None:
    if type(theta) not in (int, float) or theta not in (1, N) or len(cases) != S:
        raise ValueError("unregistered oracle case")
    for case in cases:
        pi = case["prior"]
        emissions = case["log_mass"]
        if (
            pi.shape != (H,)
            or not np.all(pi > 0.0)
            or not abs(pi.sum() - 1.0) < 1e-12
            or emissions.shape != (N, H)
            or not np.all((emissions <= 0) & (emissions >= -1e9))
            or not 0 < case["weight"] < 1
        ):
            raise ValueError("unsupported oracle shape")
    if not abs(math.fsum(case["weight"] for case in cases) - 1) < 1e-12:
        raise ValueError("scenario normalization")


def assignments(cases: list[dict], theta: float) -> Point:
    """Sum ordered categorical assignments after analytically eliminating all tables."""
    _admit(cases, theta)
    paths = np.indices((H,) * N, dtype=np.int8).reshape(N, -1)
    counts = np.stack([(paths == h).sum(axis=0) for h in range(H)], axis=1)
    joint = []
    for case in cases:
        alpha = theta * case["prior"]
        log_prior = (
            gammaln(float(theta))
            - gammaln(theta + float(N))
            + (gammaln(alpha + counts) - gammaln(alpha)).sum(axis=1)
        )
        if not abs(logsumexp(log_prior)) < TOL:
            raise ArithmeticError("ordered path normalization")
        values = case["log_mass"][np.arange(N)[:, None], paths].sum(axis=0)
        joint.append(math.log(case["weight"]) + log_prior + values)
    table = np.asarray(joint)
    weights = t1._normalize(table)
    history = np.bincount(paths[ANCHOR], weights=weights.sum(axis=0), minlength=H)
    pairs = np.zeros((2, len(t2.PAIRS)))
    for case, mass in zip(cases, weights, strict=True):
        alpha = theta * case["prior"]
        for k, (i, j) in enumerate(t2.PAIRS):
            common = paths[i] == paths[j]
            a = alpha[paths[i, common]]
            same = mass[common]
            pairs[0, k] += (same / (1 + a)).sum()
            pairs[1, k] += mass[~common].sum() + (same * a / (1 + a)).sum()
    if not np.all(np.abs(pairs.sum(axis=0) - 1) < TOL):
        raise ArithmeticError("ordered path tails")
    return Point(float(logsumexp(table)), weights.sum(axis=1), history, pairs)


def enumeration(
    cases: list[dict], theta: float
) -> tuple[t1._Support, np.ndarray, np.ndarray, Point]:
    """Reuse the T1 block factors, changing only the normalized EPPF."""
    _admit(cases, theta)
    base = t1._support(cases, t2.PAIRS, N)
    k = base.worlds.max(axis=1) + 1
    ratio = (
        k * math.log(theta / N)
        + gammaln(float(theta))
        - gammaln(float(theta + N))
        - gammaln(float(N))
        + gammaln(2.0 * N)
    )
    base = replace(base, joint=base.joint + ratio)
    joint = t1._normalize(base.joint)
    members = base.worlds == base.worlds[:, ANCHOR, None]
    conditional = np.stack(
        [
            softmax(np.log(case["prior"]) + members @ case["log_mass"], axis=1)
            for case in cases
        ]
    )
    history = np.einsum("sw,swh->h", joint, conditional)
    exact = Point(
        float(logsumexp(base.joint) + base.offset),
        joint.sum(axis=1),
        history,
        t1._events(base, joint.sum(axis=0)),
    )
    return base, joint, conditional, exact


def _events(request: dict, history: np.ndarray) -> dict[str, np.ndarray]:
    p = request["projection"]
    field = request["anchor"]["field"]
    row = p["rows"][ANCHOR]
    now = [typed.truth(h, row["valid_at"])[field] for h in p["states"]]
    past = [typed.truth(h, request["anchor"]["earlier"])[field] for h in p["states"]]
    checked = row["reports"][field]
    if checked is None:
        raise ValueError("missing registered anchor")

    def tails(flags: list[bool]) -> np.ndarray:
        take = np.asarray(flags)
        return np.array([history[take].sum(), history[~take].sum()])

    return {
        "history": history,
        "membership": np.stack(
            [tails([x in group for group in now]) for x in range(p["domains"][field])]
        ),
        "multiple": tails([len(group) > 1 for group in now]),
        "changed": tails([a != b for a, b in zip(now, past, strict=True)]),
        "disagrees": tails([a != checked for a in now]),
    }


def _verify(errors: dict, name: str, actual, expected) -> None:
    a = np.asarray(actual)
    b = np.asarray(expected)
    if a.shape != b.shape or a.dtype.kind not in "iuf":
        raise ValueError("invalid observable shape")
    typed.verify(errors, name, a, b)


def _anchor(
    request: dict, report: dict, history: np.ndarray, exact: Point, errors: dict
) -> dict:
    observed = report["anchor"]
    events = _events(request, history)
    target = _events(request, exact.history)
    deviation = {}
    for key, value in events.items():
        raw = np.exp(observed["log_states"]) if key == "history" else observed[key]
        _verify(errors, "anchor_" + key, raw, value)
        deviation[key] = float(np.max(np.abs(value - target[key])))
    return deviation


def _canonical(world: list[int]) -> bool:
    next_block = 0
    if len(world) != N:
        return False
    for block in world:
        if type(block) is not int or not 0 <= block <= next_block:
            return False
        if block == next_block:
            next_block += 1
    return True


def _validate(report: dict, request: dict, sampled: bool) -> None:
    origin = "set_trajectory_reseat_v1" if sampled else "set_trajectory_v1"
    method = "trajectory_reseat" if sampled else "exact"
    size = 4096 if sampled else 4140
    schedule = report["scenarios"]
    if (
        report["origin"] != origin
        or report["method"] != method
        or report["publishable"] is not False
        or report["abstain"] is not True
        or report["known_at"] != request["projection"]["known_at"]
        or report["scenario_count"] != S
        or (report["log_evidence"] is None) != sampled
        or any(
            type(report[key]) is not int
            or not 0 < report[key] <= request["budget"][key]
            for key in ("work", "bytes")
        )
        or any(len(report[k]) != size for k in ("worlds", "log_weights", "masses"))
        or any(not _canonical(w) for w in report["worlds"])
        or type(report["max_gap"]) not in (int, float)
        or not 0 <= report["max_gap"] <= 1
        or len(schedule) != (size if sampled else 0)
        or any(type(s) is not int or not 0 <= s < S for s in schedule)
        or (sampled and any(w != 1.0 / size for w in report["masses"]))
        or not all(type(w) is float and w > 0 for w in report["masses"])
        or not abs(math.fsum(report["masses"]) - 1) < TOL
        or not all(
            type(x) in (float, int) and math.isfinite(x) for x in report["log_weights"]
        )
    ):
        raise ValueError("invalid T5 schedule or origin")
    conditional = np.asarray([report["probabilities"], report["complements"]])
    if (
        conditional.shape != (2, len(t2.PAIRS))
        or not np.all(conditional > 0.0)
        or not np.all(np.abs(conditional.sum(axis=0) - 1) < TOL)
    ):
        raise ValueError("missing or unsupported pair event")


def _arm(arm: str) -> dict:
    theta = 8.0 if arm == "mep" else 1.0
    request = typed.mixed_input()
    request["selection"] = {
        "profile": "custom_partition_model",
        "prior": PRIORS[2 if arm == "mep" else 0],
    }
    if (
        request["queries"] != t2.PAIRS
        or request["budget"] != t2.budget()
        or request["guides"]
        or request["anchor"] != {"row": ANCHOR, "field": 0, "earlier": 3}
    ):
        raise ValueError("fixture drift")
    start = perf_counter()
    exact = run(request)
    _validate(exact, request, False)
    p = request["projection"]
    errors = {}
    cases = list(typed.law(p))
    for model, raw in zip(cases, exact["reference"], strict=True):
        for key in model:
            _verify(errors, "emission_" + key, raw[key], model[key])
    base, joint, conditional, point = enumeration(cases, theta)
    path = assignments(cases, theta)
    for name in ("log_evidence", "history", "scenarios", "pairs"):
        _verify(errors, "paths_" + name, getattr(path, name), getattr(point, name))
    if not np.array_equal(exact["worlds"], base.worlds):
        raise ArithmeticError("partition enumeration mismatch")
    _verify(errors, "exact_log_evidence", exact["log_evidence"], point.log_evidence)
    _verify(errors, "exact_partition", exact["masses"], joint.sum(axis=0))
    _verify(
        errors,
        "exact_pairs",
        [exact["probabilities"], exact["complements"]],
        point.pairs,
    )
    _anchor(request, exact, point.history, point, errors)
    ceiling = bound(p, request["selection"])
    if point.pairs[0].max() > ceiling["link_ceiling"] + TOL:
        raise ArithmeticError("exact ceiling violated")
    exact_elapsed = perf_counter() - start
    start = perf_counter()
    result = json.loads(
        licorne.general_truth_reseat_v1(
            json.dumps(request, separators=(",", ":"), allow_nan=False)
        )
    )
    elapsed = perf_counter() - start
    _validate(result, request, True)
    peak = max(result["probabilities"])
    if peak > ceiling["link_ceiling"] + TOL:
        raise ArithmeticError("conditional ceiling violated")
    if result["anchor"]["observational_tie"] != exact["anchor"]["observational_tie"]:
        raise ArithmeticError("changed observational support")
    if "reference" in result:
        for model, raw in zip(cases, result["reference"], strict=True):
            for key in model:
                _verify(errors, "sample_emission_" + key, raw[key], model[key])
    indices = [base.indices[tuple(w)] for w in result["worlds"]]
    target = logsumexp(base.joint, axis=0)[indices]
    scores = np.asarray(result["log_weights"])
    _verify(
        errors, "sample_relative_log_targets", scores - scores[0], target - target[0]
    )
    mass = t1._histogram(base, result["worlds"], result["scenarios"], result["masses"])
    history = np.einsum("sw,swh->h", mass, conditional)
    anchor = _anchor(request, result, history, point, errors)
    estimates = np.asarray([result["probabilities"], result["complements"]])
    diagnostics = t1._diagnostics(result, t2.PAIRS)
    if diagnostics["required"] != 33:
        raise ValueError("incomplete diagnostic inputs")
    for key in ("rank", "folded", "bulk", "tail", "mcse"):
        diagnostics[key + "_missing"] = (
            diagnostics["required"] - diagnostics[key + "_available"]
        )
    return {
        "theta": theta,
        "ceiling": ceiling["link_ceiling"],
        "exact_max_pair": float(point.pairs[0].max()),
        "max_conditional": peak,
        "exact_mean_pair": float(point.pairs[0].mean()),
        "deterministic_errors": errors,
        "sample": {
            **t2._distance(base, mass, joint),
            "anchor_max_errors": anchor,
            "conditional": t1._compare_pairs(estimates, point.pairs),
            "diagnostics": diagnostics,
            "retained": len(indices),
            "work": result["work"],
            "reserved_bytes": result["bytes"],
            "elapsed_seconds": elapsed,
        },
        "oracle_seconds": exact_elapsed,
    }


def comparison() -> dict:
    start = perf_counter()
    arms = {arm: _arm(arm) for arm in ("mep", "dp")}
    return {
        "protocol": "T5_oracle",
        "publication": False,
        "eligible": False,
        "abstain": True,
        "seed": t2.SEED,
        "budget_per_arm": t2.budget(),
        "arms": arms,
        "partitions_per_scenario": 4140,
        "paths_per_scenario": H**N,
        "scenarios": S,
        "diagnostic_status": "passed"
        if all(a["sample"]["diagnostics"]["status"] == "passed" for a in arms.values())
        else "indeterminate",
        "elapsed_seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    typed.output(comparison)
