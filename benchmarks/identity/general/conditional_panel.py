"""Private F4 evaluation and eligibility checks. No external publication authority."""

import argparse
import hashlib
import json
import math
import sys
import warnings
from time import perf_counter

import numpy as np

from . import conditional as c
from . import evaluation, fitted_frames, forest
from . import fitted_panel as f3
from .literal import PANELS
from .orbit import METRICS, SNAPSHOTS
from .scale import limits, usage
from .splits import closed_groups

FRAMES = ("original", "additional", "third")
REVISION = "5b6ebfccf3fb21d614bdc229e27eff86022cb950"


def reference(dataset: str, frame: str) -> dict:
    """Keep the original F3 digest pins and development denominators."""
    key = ("fitted_" if frame == "original" else "fitted_new_") + dataset.replace(
        "-", "_"
    )
    raw = (SNAPSHOTS / (key + ".jsonl")).read_bytes()
    entry = json.loads((SNAPSHOTS / "manifest.json").read_text())[REVISION[:7]]
    if (
        entry["commit"] != REVISION
        or hashlib.sha256(raw).hexdigest() != entry["sha256"][key]
    ):
        raise ValueError("unverified source")
    old = json.loads(raw)
    if (
        old["protocol"] != "F3"
        or old["refusal"] is not None
        or old["dataset"] != dataset
        or old["fresh"] is not (frame != "original")
        or old["eligible"] is not False
        or old["publication"] is not False
        or old["abstain"] is not True
    ):
        raise ValueError("unverified experiment")
    return old


def compare(expected, actual) -> None:
    """Reject missing, type-changed, stale and non-finite control data."""
    if type(expected) is not type(actual):
        raise ValueError("changed type")
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError("changed keys")
        for k, v in expected.items():
            compare(v, actual[k])
    elif isinstance(expected, list):
        for v, w in zip(expected, actual, strict=True):
            compare(v, w)
    elif isinstance(expected, float):
        if not abs(expected - actual) < 1e-10:
            raise ValueError("changed value")
    elif expected != actual:
        raise ValueError("changed control")


def contrasts(draws: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The interaction is a difference of paired contrasts on each common draw."""
    out = {
        a + "_minus_" + b: draws[a] - draws[b]
        for a, b in (
            ("CC", "JJ"),
            ("JC", "JJ"),
            ("CC", "CJ"),
            ("CC", "JC"),
            ("CJ", "JJ"),
        )
    }
    out["interaction"] = out["CC_minus_JC"] - out["CJ_minus_JJ"]
    for name in ("fixed", "f2", "splink", "prevalence"):
        label = "CC_minus_" + name
        out[label] = draws["CC"] - draws[name]
        for margin in (2, 5):
            out[f"{label}_{margin}pct"] = draws["CC"] - (1 + margin / 100) * draws[name]
    return out


def forecast(study, x, labels, td, y, ud, held) -> tuple[dict, dict] | None:
    """Forecast without held-out labels, then score the frozen estimates separately."""
    audit = c.Audit()
    try:
        train = c.native(x, labels, td)
        estimates, checks = c.predict(study, train, audit)
        test = c.native(y, held, ud)
        scores, checks["prediction_error"] = c.assess(
            study, estimates, test, len(held), audit
        )
    except ArithmeticError:
        return None
    if (train.charge["linked"], train.charge["unlinked"]) != (
        test.charge["linked"],
        test.charge["unlinked"],
    ):
        raise ValueError("changed dictionary classes")
    return estimates, {
        "partition": scores,
        "audit": checks
        | audit.report()
        | {
            "control": {
                k: study.audit[k]
                for k in ("omitted_mass_bound", "omitted_weights", "omitted_products")
            },
            "training_omissions": train.omitted,
            "scoring_omissions": test.omitted,
            "training_charge": train.charge,
            "scoring_charge": test.charge,
        },
        "diagnostics": {k: v.summary for k, v in estimates.items()},
    }


def _verify(old: dict, report: dict, frame: str) -> None:
    if report["refusal"] is not None:
        raise ValueError("unavailable F3 controls")
    if frame == "third":
        for key in ("dictionary", "labelled"):
            compare(old["folds"][key], report["folds"][key])
        compare(old["projection"]["fit"], report["projection"]["fit"])
        for arm in old["diagnostics"]:
            compare(
                old["diagnostics"][arm]["training"],
                report["diagnostics"][arm]["training"],
            )
    else:
        for key in (
            "selection",
            "training",
            "roster",
            "units",
            "universe",
            "stream",
            "seed",
            "resamples",
            "folds",
            "projection",
            "scores",
            "intervals",
            "differences",
            "points",
            "control_charge",
        ):
            compare(old[key], report[key])


def evaluate(dataset: str, frame: str) -> dict:
    old = reference(dataset, frame)
    fresh = frame != "original"
    prepared = f3.prepare(dataset, fresh, third=frame == "third")
    study = prepared.study
    if study is None:
        raise ValueError("F3 control unavailable")
    t, u = prepared.labelled, prepared.test
    units = closed_groups(u)
    result = forecast(
        study,
        prepared.x,
        closed_groups(t),
        forest.orders(len(t.records)),
        prepared.y,
        forest.orders(len(u.records)),
        units,
    )
    original = f3.controls(prepared, fresh)
    _verify(old, original, frame)
    metadata = prepared.fixed | {
        k: original[k] for k in ("folds", "orders", "cells", "recurrence_terms")
    }
    if result is None:
        return metadata | {"refusal": "numerical"}
    forecasts, details = result
    predictions = {name: tuple(v.tails) for name, v in forecasts.items()}
    for name in ("fixed", "f2", "splink", "prevalence"):
        predictions[name] = prepared.predictions[name]
    queries = u.pairs()
    truth = [p in u.annotation for p in queries]
    scores = {
        name: evaluation.scores(truth, *pred) for name, pred in predictions.items()
    }
    draws = evaluation.bootstrap(
        units, queries, truth, predictions, stream=metadata["stream"]
    )
    for name, metrics in scores.items():
        if not np.isfinite(draws[name]).all() or not all(
            math.isfinite(metrics[k]) and abs(metrics[k] - draws[name][0, i]) < 1e-10
            for i, k in enumerate(METRICS)
        ):
            raise ArithmeticError("invalid paired scores")
    intervals = evaluation.intervals(draws)
    for name in ("fixed", "f2", "splink", "prevalence"):
        compare(original["scores"][name], scores[name])
        compare(original["intervals"][name], intervals[name])
    for key in METRICS:
        compare(original["scores"]["joint"][key], scores["JJ"][key])
    delta = contrasts(draws)
    return (
        metadata
        | details
        | {
            "refusal": None,
            "scores": scores,
            "intervals": intervals,
            "differences": evaluation.intervals(delta),
            "points": {
                k: dict(zip(METRICS, v[0].tolist(), strict=True))
                for k, v in delta.items()
            },
        }
    )


def run(dataset: str, frame: str) -> dict:
    if (
        dataset not in PANELS
        or frame not in FRAMES
        or (frame != "original" and dataset not in f3.EXTRA)
    ):
        raise ValueError("unapproved panel")
    status = {
        "dataset": dataset,
        "frame": frame,
        "protocol": "F4",
        "eligible": False,
        "abstain": True,
        "publication": False,
    }
    try:
        return status | evaluate(dataset, frame)
    except fitted_frames.ThirdFrameShortage as error:
        if frame != "third":
            raise ValueError("lost frozen panel") from error
        return status | {"refusal": "insufficient_support"}


if __name__ == "__main__":
    sys.excepthook = lambda kind, *_: print(
        "private F4 failure", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _msg, kind, *args, **kwargs: print(
        "F4 warning", kind.__name__, file=sys.stderr
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    parser.add_argument("frame", choices=FRAMES)
    args = parser.parse_args()
    start = perf_counter()
    report = run(args.dataset, args.frame)
    report.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    print(json.dumps(report, allow_nan=False))
