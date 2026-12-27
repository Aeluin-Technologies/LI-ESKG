"""Private K5 panel comparison on fixed entity splits with paired loss contrasts."""

import argparse
import hashlib
import json
import math
from time import perf_counter

import numpy as np

from . import evaluation, fitted_frames
from . import key_panel as anchor
from . import resolution_panel as k3
from .conditional_panel import FRAMES, compare
from .fitted_panel import EXTRA
from .forest_panel import frame
from .key_model import Dictionary, project
from .literal import PANELS
from .nested_model import PROJECTIONS, design
from .orbit import METRICS, SNAPSHOTS
from .public import DOMAINS
from .scale import limits, usage
from .sources import load_public
from .splits import closed_groups
from .transfer_model import estimate
from .transfer_oracle import output

REVISION = "4556753afc9b357765b50be054a28a9fb0917a58"


def reference(dataset, kind):
    prior = k3.reference(dataset, kind)
    name = "resolution_" + kind + "_" + dataset.replace("-", "_")
    raw = (SNAPSHOTS / (name + ".jsonl")).read_bytes()
    pin = json.loads((SNAPSHOTS / "manifest.json").read_bytes())[REVISION[:7]]
    if (
        pin["commit"] != REVISION
        or hashlib.sha256(raw).hexdigest() != pin["sha256"][name]
    ):
        raise ValueError("unverified control")
    old = json.loads(raw)
    if (
        old["protocol"] != "K3"
        or old["eligible"] is not False
        or old["publication"] is not False
        or old["abstain"] is not True
    ):
        raise ValueError("unauthorized control")
    for field in (
        "dataset",
        "frame",
        "selection",
        "training",
        "roster",
        "units",
        "universe",
        "folds",
        "stream",
        "resamples",
    ):
        compare(prior[field], old[field])
    k3.check_controls(prior, old["audit"], old["scores"], old["intervals"])
    return old, prior


def fourth(dataset):
    """Only absence of support on the last draw permits a shortage record."""
    if dataset not in EXTRA:
        raise ValueError("unapproved panel")
    train, first, _ = frame(dataset)
    a, t = fitted_frames.folds(train)
    full = load_public(dataset)
    second = fitted_frames.additional(full, train, first)
    third = fitted_frames.third(full, train, first, second)
    try:
        last = fitted_frames._remaining(full, (train, first, second, third), 20270109)
    except fitted_frames.InsufficientFrame:
        return None
    if not 0 < len(last.annotation) < len(last.pairs()):
        return None
    return anchor.prepare(train, a, t, last, 400 + list(DOMAINS).index(dataset))


def contrasts(draws):
    pairs = [
        ("grid", "grid_pair"),
        ("coarse", "coarse_pair"),
        ("fine", "fine_pair"),
        ("fine", "grid"),
        ("fine", "mean"),
        ("fine", "coarse"),
        ("fine_pair", "grid_pair"),
        ("fine_pair", "integrated"),
    ]
    result = {a + "_minus_" + b: draws[a] - draws[b] for a, b in pairs}
    for arm in ("fine", "integrated"):
        for tag, m in (("", 1.0), ("_2pct", 1.02), ("_5pct", 1.05)):
            result[arm + "_minus_splink" + tag] = draws[arm] - m * draws["splink"]
    return result


def score(u, queries, fits, stream, baseline):
    truth = [p in u.annotation for p in queries]
    scores = {name: evaluation.scores(truth, *v) for name, v in fits.items()}
    draws = evaluation.bootstrap(closed_groups(u), queries, truth, fits, stream=stream)
    differences = contrasts(draws)
    if len(fits) != 10 or draws.keys() != fits.keys() or len(differences) != 14:
        raise ValueError("incomplete design")
    for values in (draws | differences).values():
        if values.shape != (2001, 2) or not np.isfinite(values).all():
            raise ArithmeticError("invalid bootstrap")
    for key, v in draws.items():
        if not all(
            abs(scores[key][k] - v[0, m]) < 1e-10 for m, k in enumerate(METRICS)
        ):
            raise ArithmeticError("unaligned point scores")
    for key in anchor.CONTROLS:
        if key in baseline and not np.max(abs(draws[key] - baseline[key])) < 1e-10:
            raise ArithmeticError("unaligned control")
        baseline[key] = draws[key]
    return {
        "scores": scores,
        "intervals": evaluation.intervals(draws),
        "differences": evaluation.intervals(differences),
        "points": {
            k: dict(zip(METRICS, x[0].tolist(), strict=True))
            for k, x in differences.items()
        },
    }


def validate(old, prior, axis, result, background):
    compare(old["audit"][axis]["native"], result["audit"]["native"])
    for current, previous in (
        ("grid", axis + "_cut"),
        ("prevalence", "prevalence"),
        ("splink", "splink"),
    ):
        for field in ("intervals", "scores"):
            compare(old[field][previous], result[field][current])
    for cell, x in result["audit"]["native"].items():
        for phase, value in background.items():
            compare(
                prior["audit"][axis]["cells"][cell]["log_" + phase], value + x[phase]
            )


def run(dataset, kind):
    start = perf_counter()
    worker = limits()
    if worker["verified"] is not True:
        raise ValueError("unverified guest")
    header = {
        "protocol": "K5",
        "dataset": dataset,
        "frame": kind,
        "eligible": False,
        "publication": False,
        "abstain": True,
        "worker": worker,
    }
    if kind == "fourth":
        sample = fourth(dataset)
        if sample is None:
            return header | {
                "refusal": "insufficient_support",
                "stream": 400 + list(DOMAINS).index(dataset),
                "usage": usage(),
                "seconds": perf_counter() - start,
            }
        a, t, u, queries, controls, meta = sample
    else:
        old, prior = reference(dataset, kind)
        a, t, u, queries, controls, meta = anchor.reconstruct(dataset, kind, old)
    q = Dictionary(a.records)
    background = {
        "training": q.complete(project(t.records)),
        "prediction": q.complete(project(u.records)),
    }
    if not all(math.isfinite(x) and x < 0 for x in background.values()):
        raise ArithmeticError("invalid background")
    results = {}
    baseline = {}
    for axis, depth in PROJECTIONS.items():
        d = design(q, t.records, closed_groups(t), u.records, depth)
        estimates, audit = estimate(d, queries)
        audit["log_training"] = audit["training"] + background["training"]
        result = score(u, queries, controls | estimates, meta["stream"], baseline) | {
            "audit": audit
        }
        if kind != "fourth":
            validate(old, prior, axis, result, background)
        results[axis] = result
    return (
        meta
        | header
        | {
            "refusal": None,
            "background": background,
            "fields": results,
            "seconds": perf_counter() - start,
            "usage": usage(),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    parser.add_argument("frame", choices=(*FRAMES, "fourth"))
    args = parser.parse_args()
    output(lambda: run(args.dataset, args.frame))
