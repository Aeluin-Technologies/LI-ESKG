"""Private F3 evaluator. Models see only the supervised folds and unlabelled rows."""

import argparse
import hashlib
import json
import math
import sys
import warnings
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np

from . import evaluation, fitted_copy, fitted_frames, forest, token_copy
from .forest_panel import frame
from .literal import PANELS
from .orbit import METRICS, SNAPSHOTS
from .public import DOMAINS, SPEC, structured
from .scale import limits, usage
from .sources import Population, load_public
from .splits import InsufficientFrame, closed_groups
from .token_panel import check_control

EXTRA = ("abt-buy", "amazon-google", "dblp-acm")


def reference(dataset: str) -> dict:
    """Check the exact preceding joint channel before admitting controls."""
    label = "token_" + dataset.replace("-", "_")
    entry = json.loads((SNAPSHOTS / "manifest.json").read_text())["45cc03b"]
    raw = (SNAPSHOTS / (label + ".jsonl")).read_bytes()
    if (
        entry["commit"] != "45cc03b1a0b24dd79fd1b70f28bf92cfafadabe7"
        or hashlib.sha256(raw).hexdigest() != entry["sha256"][label]
    ):
        raise ValueError("changed reference")
    return json.loads(raw)


def contrasts(draws: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Contrasts always use the same resampled entities and the same denominator."""
    out = {
        name + "_minus_fixed": draws[name] - draws["fixed"]
        for name in ("distortion", "cardinality", "joint")
    }
    out["fixed_minus_f2"] = draws["fixed"] - draws["f2"]
    for name in ("distortion", "cardinality", "f2", "splink", "prevalence"):
        key = "joint_minus_" + name
        out[key] = draws["joint"] - draws[name]
        if name in ("f2", "splink", "prevalence"):
            for margin in (2, 5):
                out[f"{key}_{margin}pct"] = (
                    draws["joint"] - (1 + margin / 100) * draws[name]
                )
    return out


def _counts(p: Population) -> dict:
    return {
        "rows": len(p.records),
        "units": len(set(closed_groups(p))),
        "pairs": len(p.pairs()),
        "positive": len(p.annotation),
        "sources": [sum(r.source == i for r in p.records) for i in range(2)],
    }


def _verify(frozen: dict, scores: dict, intervals: dict) -> None:
    for name, old in (
        ("prevalence", "prevalence"),
        ("splink", "splink"),
        ("f2", "joint"),
    ):
        check_control(scores[name], frozen["scores"][old])
        for metric in METRICS:
            was = frozen["intervals"][old][metric]
            now = intervals[name][metric]
            if now["valid"] != was["valid"] or not all(
                abs(x - y) < 1e-10
                for x, y in zip(now["interval"], was["interval"], strict=True)
            ):
                raise ValueError("changed control interval")


@dataclass(frozen=True, repr=False)
class Prepared:
    """Private projections and controls retained for a single authorized evaluation."""

    fixed: dict
    frozen: dict
    dictionary: Population
    labelled: Population
    test: Population
    x: dict
    y: dict
    projection: dict
    predictions: dict
    charges: dict
    meta: dict
    study: fitted_copy.Study | None


def prepare(dataset: str, fresh: bool, *, third: bool = False) -> Prepared:
    """Reconstruct the original cell calculations before any scoring."""
    if third and (not fresh or dataset not in EXTRA):
        raise ValueError("unapproved third panel")
    train, development, literal = frame(dataset)
    frozen = reference(dataset)
    fixed = {
        "dataset": dataset,
        "selection": SPEC,
        "seed": forest.SEED,
        "training": len(train.records),
        "roster": len(development.records),
        "units": len(set(closed_groups(development))),
        "universe": development.universe,
        "stream": 100 + list(DOMAINS).index(dataset),
        "resamples": evaluation.BOOT,
    }
    if (
        frozen["protocol"] != "F2"
        or any(frozen[k] != v for k, v in fixed.items())
        or fixed["units"] != literal["units"]
        or frozen["diagnostics"]["joint"]["orders"] != 100
    ):
        raise ValueError("changed development inputs")
    test = development
    if fresh:
        full_source = load_public(dataset)
        test = fitted_frames.additional(full_source, train, development)
        if third:
            test = fitted_frames.third(full_source, train, development, test)
    n = len(test.records)
    design = forest.orders(n)
    units = closed_groups(test)
    queries = test.pairs()
    if not 0 < len(test.annotation) < len(queries) <= 130816:
        raise InsufficientFrame("insufficient test support")
    if queries != [
        (i, j)
        for i, j in combinations(range(n), 2)
        if test.universe == "all_pairs"
        or test.records[i].source != test.records[j].source
    ]:
        raise ValueError("changed query order")
    fixed.update(
        roster=n,
        units=len(set(units)),
        stream=fixed["stream"] + 100 * (int(fresh) + int(third)),
    )
    a, t = fitted_frames.folds(train)
    x, fit_projection = token_copy.request(a, t.records)
    y, test_projection = token_copy.request(a, test.records)
    full, control_projection = token_copy.request(train, test.records)
    if not fresh and control_projection != frozen["projection"]:
        raise ValueError("changed projection")
    w, root, charges = token_copy.channel(full | {"arm": "joint"})
    if not fresh and charges != frozen["per_arm"]:
        raise ValueError("changed control charges")
    control, meta = token_copy.solve(w, root, design, queries)
    del w
    base = (len(train.annotation) + 1) / (len(train.pairs()) + 2)
    predictions = {
        "prevalence": (np.full(len(queries), base), np.full(len(queries), 1 - base)),
        "splink": structured(train, test.records, queries, base),
        "f2": control,
    }
    labels = closed_groups(t)
    td = forest.orders(len(t.records))
    try:
        study = fitted_copy.compute(x, labels, y, queries, td, design)
    except ArithmeticError:
        study = None
    if study is not None:
        predictions.update({k: tuple(v.tails) for k, v in study.arms.items()})
    return Prepared(
        fixed,
        frozen,
        a,
        t,
        test,
        x,
        y,
        {"fit": fit_projection, "test": test_projection},
        predictions,
        charges,
        meta,
        study,
    )


def controls(prepared: Prepared, fresh: bool) -> dict:
    """Score only the F3 predictions with their original bootstrap stream."""
    fixed, frozen = prepared.fixed, prepared.frozen
    a, t, test = prepared.dictionary, prepared.labelled, prepared.test
    predictions, study = prepared.predictions, prepared.study
    n = len(test.records)
    units = closed_groups(test)
    queries = test.pairs()
    truth = [p in test.annotation for p in queries]
    scores = {
        name: evaluation.scores(truth, *pred) for name, pred in predictions.items()
    }
    draws = evaluation.bootstrap(
        units, queries, truth, predictions, stream=fixed["stream"]
    )
    for name, metrics in scores.items():
        if not np.isfinite(draws[name]).all() or not all(
            math.isfinite(metrics[k]) and abs(metrics[k] - draws[name][0, i]) < 1e-10
            for i, k in enumerate(METRICS)
        ):
            raise ArithmeticError("inconsistent scores")
    intervals = evaluation.intervals(draws)
    if not fresh:
        _verify(frozen, scores, intervals)
    if study is None:
        return fixed | {"refusal": "numerical"}
    diagnostics = {k: v.summary for k, v in study.arms.items()}
    audit = study.audit
    delta = contrasts(draws)
    return fixed | {
        "refusal": None,
        "folds": {
            "dictionary": _counts(a),
            "labelled": _counts(t),
            "test": _counts(test),
        },
        "projection": prepared.projection,
        "audit": audit,
        "control_charge": prepared.charges,
        "control": prepared.meta,
        "diagnostics": diagnostics,
        "orders": forest.ORDERS,
        "cells": len(fitted_copy.GRID),
        "recurrence_terms": 2 * 17 * forest.ORDERS * sum(i * i for i in range(n)),
        "scores": scores,
        "intervals": intervals,
        "differences": evaluation.intervals(delta),
        "points": {
            k: dict(zip(METRICS, v[0].tolist(), strict=True)) for k, v in delta.items()
        },
    }


def evaluate(dataset: str, fresh: bool) -> dict:
    """Run every fixed comparison, or retain an explicit support or numerical refusal."""
    return controls(prepare(dataset, fresh), fresh)


def run(dataset: str, fresh: bool) -> dict:
    """Never reclassify provenance or authority failure as a numerical refusal."""
    if dataset not in PANELS or (fresh and dataset not in EXTRA):
        raise ValueError("unapproved panel")
    status = {
        "dataset": dataset,
        "fresh": fresh,
        "protocol": "F3",
        "eligible": False,
        "abstain": True,
        "publication": False,
    }
    try:
        return status | evaluate(dataset, fresh)
    except InsufficientFrame:
        return status | {"refusal": "insufficient_support"}


if __name__ == "__main__":
    sys.excepthook = lambda kind, *_: print(
        "private F3 failure", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _msg, kind, *args, **kwargs: print(
        "F3 warning", kind.__name__, file=sys.stderr
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    report = run(args.dataset, args.fresh)
    report.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    print(json.dumps(report, allow_nan=False))
