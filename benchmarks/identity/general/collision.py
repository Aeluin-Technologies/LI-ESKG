"""I2 attainable loss bounds for finite-support, zero-discount v2."""

import hashlib
import json
import math
import sys
import warnings
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from . import evaluation
from .independent import PRIVATE
from .literal import PANELS
from .orbit import METRICS, exceeds
from .projection import fit
from .public import DOMAINS, SPEC, _legacy, structured
from .scale import limits, usage
from .sources import DATA, load_public
from .splits import closed_groups, split_by_component

SNAPSHOTS = Path("docs/general/evidence")
MANIFEST = "2f93a5e3be90d005f6dc992f73cbbad2500366ac7c5f1c9e63e6271848d3221f"
TOL = 1e-10


def registered(selection: dict) -> None:
    if selection != SPEC or selection != {
        "profile": "standard_entity_resolution",
        "prior": {"family": "mep-v1", "lambda_ppm": 1000000, "discount_ppm": 0},
    }:
        raise ValueError("unregistered prior")


def simplex(v, n: int) -> None:
    if (
        len(v) != n
        or any(type(x) is not float or not 0 < x <= 1 for x in v)
        or abs(math.fsum(v) - 1) > 1e-12
    ):
        raise ValueError("invalid simplex")


def concentration(model: dict, theta: int) -> float:
    """Minimum restaurant concentration across every reachable state."""
    h = len(model["states"])
    scenarios = model["scenarios"]
    if (
        type(theta) is not int
        or not 1 <= theta <= 512
        or not 1 <= h <= 8
        or len(model["classes"]) != h
        or not 1 <= len(scenarios) <= 4
    ):
        raise ValueError("invalid finite support")
    simplex([s["weight"] for s in scenarios], len(scenarios))
    for s in scenarios:
        simplex(s["prior"], h)
    return theta * min(min(s["prior"]) for s in scenarios)


def check_grid(model: dict) -> None:
    """Check all reconstructed trajectory probabilities without labels."""
    fields = [s["versions"][0]["fields"] for s in model["states"]]
    active = [x[0] == fields[0][0] and x[-1] != fields[0][-1] for x in fields]
    if not 0 < sum(active) < len(fields):
        raise ValueError("invalid interaction")
    for beta, s in zip((0.0, 1.0), model["scenarios"], strict=True):
        denominator = len(fields) + sum(active) * math.expm1(beta)
        for mass, on in zip(s["prior"], active, strict=True):
            if not abs(mass - math.exp(beta * on) / denominator) < TOL:
                raise ValueError("changed trajectory law")


def losses(f: float, a: float) -> dict:
    if not 0 <= f <= 1 or not 0 < a <= 512:
        raise ValueError("invalid bound")
    return {"brier": f * (a / (1 + a)) ** 2, "log_loss": f * math.log1p(a)}


def agree(actual: dict, control: dict) -> None:
    if any(not abs(actual[k] - control[k]) < TOL for k in METRICS):
        raise ValueError("changed comparator")


def compare(
    units: list[int],
    pairs: list[tuple[int, int]],
    y: np.ndarray,
    splink: tuple,
    a: float,
    stream: int,
) -> dict:
    """Resample the same entities for prevalence and control. Keep the fit frozen."""
    # The binary Brier score of y/2 is exactly one quarter of prevalence.
    # This permits the existing entity bootstrap to share all multiplicities.
    half = y.astype(float) / 2
    draws = evaluation.bootstrap(
        units, pairs, y, {"quarter": (half, 1 - half), "splink": splink}, stream=stream
    )
    prevalence = 4 * draws["quarter"][:, 0]
    control = draws["splink"]
    if (
        control.shape != (2001, 2)
        or not np.isfinite(control[0]).all()
        or abs(prevalence[0] - y.mean()) >= TOL
    ):
        raise ValueError("invalid paired sample")
    penalty = losses(1.0, a)
    lower = losses(float(y.mean()), a)
    margins = {}
    for margin in (0.02, 0.05):
        group = {}
        for i, k in enumerate(METRICS):
            delta = prevalence * penalty[k] - (1 + margin) * control[:, i]
            finite = delta[1:][np.isfinite(delta[1:])]
            if len(finite) < 1900:
                raise ValueError("insufficient entity bootstrap")
            group[k] = {
                "point": float(delta[0]),
                "interval": np.quantile(finite, [0.025, 0.975]).tolist(),
                "valid": len(finite),
                "result": exceeds(lower[k], float(control[0, i]), margin),
            }
        margins[str(margin)] = group
    return {
        "floor": lower,
        "splink": dict(zip(METRICS, control[0].tolist(), strict=True)),
        "margins": margins,
    }


def frozen(key: str) -> dict:
    if key not in PANELS:
        raise ValueError("unknown control")
    blob = (SNAPSHOTS / "manifest.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != MANIFEST:
        raise ValueError("changed manifest")
    name = "public_" + key.replace("-", "_")
    raw = (SNAPSHOTS / (name + ".jsonl")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(blob)["sha256"][name]:
        raise ValueError("changed control")
    report = json.loads(raw)
    if (
        report["dataset"] != key
        or report["publication"] is not False
        or report.get("additional_edges_if_closed", 0)
    ):
        raise ValueError("invalid control")
    reference = report["posterior"]
    registered(reference["selection"])
    if (
        reference["eligible"] is not False
        or reference["publication"] is not False
        or reference["abstain"] is not True
    ):
        raise ValueError("unexpected authority")
    return reference


def evaluate(key: str) -> dict:
    ref = frozen(key)
    if key in DATA:
        train, test = split_by_component(load_public(key))
    else:
        train, test, _ = _legacy(key)
    n = len(test.records)
    if (
        not 2 <= len(train.records) == ref["training"] <= 512
        or not 2 <= n == ref["test"] <= 512
        or train.splits
        or test.splits
        or test.universe != ref["universe"]
        or test.universe not in ("all_pairs", "cross_source")
    ):
        raise ValueError("changed roster")
    closed_groups(train)
    units = closed_groups(test)
    pairs = test.pairs()
    control = ref["scores"]["splink"]
    if (
        not 0
        < len(test.annotation)
        == control["positive"]
        < len(pairs)
        == control["n"]
        == ref["pair_count"]
        <= 126756
        or len(set(units)) != ref["units"]
        or pairs
        != [
            (i, j)
            for i, j in combinations(range(n), 2)
            if test.universe == "all_pairs"
            or test.records[i].source != test.records[j].source
        ]
    ):
        raise ValueError("incomplete frame")

    model, audit = fit(train, test.records)
    expected = ref["details"]["v2"]["projection"].copy()
    old = expected.pop("weights")
    new = audit.pop("weights")
    if (
        audit != expected
        or len(model["states"]) != audit["states"]
        or not audit["interaction_nonconstant"]
        or new != [s["weight"] for s in model["scenarios"]]
        or any(not abs(x - y) < TOL for x, y in zip(old, new, strict=True))
    ):
        raise ValueError("changed fit")
    a = concentration(model, n)
    check_grid(model)
    base = (len(train.annotation) + 1) / (len(train.pairs()) + 2)
    splink = structured(train, test.records, pairs, base)
    y = np.array([p in test.annotation for p in pairs])
    stream = list(DOMAINS).index(key)
    result = compare(units, pairs, y, splink, a, stream)
    agree(result["splink"], control)
    return result | {
        "dataset": key,
        "stream": stream,
        "rows": n,
        "queries": len(pairs),
        "positive": len(test.annotation),
        "units": len(set(units)),
        "states": len(model["states"]),
        "concentration": a,
        "link_ceiling": 1 / (1 + a),
        "separation_floor": a / (1 + a),
    }


def main() -> None:
    sys.excepthook = lambda *_: print("private I2 control failed", file=sys.stderr)
    start = perf_counter()
    with warnings.catch_warnings():
        warnings.showwarning = lambda *_args, **_kwargs: print(
            "I2 library warning", file=sys.stderr
        )
        reports = [evaluate(k) for k in PANELS]
    response = json.dumps(
        {
            "protocol": "I2",
            "panels": reports,
            "bootstrap": evaluation.BOOT,
            "usage": usage(),
            "worker": limits(),
            "seconds": perf_counter() - start,
            **PRIVATE,
        },
        allow_nan=False,
    )
    if len(response.encode()) > 65536:
        raise ValueError("I2 output limit")
    print(response)


if __name__ == "__main__":
    main()
