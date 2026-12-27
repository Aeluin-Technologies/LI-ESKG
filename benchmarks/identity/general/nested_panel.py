"""Private K2 reports on the twelve inspected K1 populations."""

import argparse
import hashlib
import json
import math
import sys
import warnings
from time import perf_counter

import numpy as np

from . import evaluation
from . import key_panel as anchor
from .conditional_panel import FRAMES, compare
from .key_model import Dictionary, fit, project
from .literal import PANELS
from .nested_model import CELLS, PRIORS, PROJECTIONS, combine, design
from .orbit import METRICS, SNAPSHOTS
from .scale import limits, usage
from .splits import closed_groups

REVISION = "7d8d2a7c6ea8e734dc97952f3749b05438a78ea9"
CONTROLS = (*anchor.CONTROLS, "fixed33")
ARMS = ("equal", "partial", "pooled", "hierarchical")


def reference(dataset, kind):
    old = anchor.reference(dataset, kind)
    name = "key_" + kind + "_" + dataset.replace("-", "_")
    data = (SNAPSHOTS / (name + ".jsonl")).read_bytes()
    pin = json.loads((SNAPSHOTS / "manifest.json").read_bytes())[REVISION[:7]]
    if (
        pin["commit"] != REVISION
        or hashlib.sha256(data).hexdigest() != pin["sha256"][name]
    ):
        raise ValueError("unverified control")
    fixed = json.loads(data)
    if (
        fixed["protocol"] != "K1"
        or fixed["eligible"] is not False
        or fixed["publication"] is not False
        or fixed["abstain"] is not True
    ):
        raise ValueError("control mismatch")
    for field in (
        "dataset",
        "frame",
        "stream",
        "training",
        "roster",
        "folds",
        "selection",
        "units",
        "universe",
        "resamples",
    ):
        compare(old[field], fixed[field])
    for name in anchor.CONTROLS:
        for field in ("scores", "intervals"):
            compare(old[field][name], fixed[field][name])
    return fixed


def contrasts(d):
    out = {}
    for group in PROJECTIONS:
        for arm in ARMS:
            name = group + "_" + arm
            for ref in ("fixed33", "splink"):
                for tag, mult in (("", 1.0), ("_2pct", 1.02), ("_5pct", 1.05)):
                    out[name + "_minus_" + ref + tag] = d[name] - mult * d[ref]
        for x, y in (("hierarchical", "pooled"), ("pooled", "partial")):
            out[group + "_" + x + "_minus_" + y] = (
                d[group + "_" + x] - d[group + "_" + y]
            )
    for arm in ARMS:
        out["first_minus_second_" + arm] = d["first_" + arm] - d["second_" + arm]
    if len(out) != 56:
        raise ValueError("lost contrast")
    return out


def aligned(groups, queries, truth, predictions, stream):
    draws = {}
    for name in PROJECTIONS:
        part = {
            k: v
            for k, v in predictions.items()
            if k in CONTROLS or k.startswith(name + "_")
        }
        if len(part) != 7:
            raise ValueError("lost fit")
        block = evaluation.bootstrap(groups, queries, truth, part, stream=stream)
        if block.keys() != part.keys():
            raise ValueError("lost sample")
        for k, v in block.items():
            if (
                v.shape != (2001, 2)
                or not np.isfinite(v).all()
                or (k in draws and not np.max(abs(v - draws[k])) < 1e-10)
            ):
                raise ArithmeticError("unaligned draws")
            draws[k] = v
    return draws


def predict(a, t, labels, u, queries):
    q = Dictionary(a)
    training = project(t)
    observed = project(u)
    background = (q.complete(training), q.complete(observed))
    control = fit(q, training, labels, observed, (3, 3), "fixed")
    predictions = {"fixed33": control.pairs(queries)}
    audits = {}
    for name, depth in PROJECTIONS.items():
        problem = design(q, t, labels, u, depth)
        parts = {k: problem.solve(k) for k in CELLS}
        models = parts | {k: combine(parts, k) for k in PRIORS}
        diffs = [
            np.max(abs(np.log(x) - np.log(y)))
            for x, y in zip(
                models["joint"].pairs(queries), predictions["fixed33"], strict=True
            )
        ]
        gap = float(max(diffs))
        if not gap < 1e-10:
            raise ArithmeticError("joint reductions disagree")
        audit = {}
        for k, model in models.items():
            record = model.audit.copy()
            for phase, offset in zip(
                ("training", "prediction"), background, strict=True
            ):
                full = offset + record[phase]
                if not math.isfinite(full):
                    raise ArithmeticError("missing observation factor")
                if (
                    k == "joint"
                    and not abs(record[phase] - control.audit[phase][0]) < 1e-10
                ):
                    raise ArithmeticError("joint evidence disagreement")
                record["log_" + phase] = full
            audit[k] = record
            if k in ARMS:
                predictions[name + "_" + k] = model.pairs(queries)
        single = None
        if len(set(problem.sources + problem.train_sources)) == 1:
            single = float(
                max(
                    np.max(abs(x - y))
                    for x, y in zip(
                        predictions[name + "_pooled"],
                        predictions[name + "_hierarchical"],
                        strict=True,
                    )
                )
            )
            if not single < 1e-10:
                raise ArithmeticError("single-source disagreement")
        audits[name] = {
            "cells": audit,
            "max_log_control_error": gap,
            "single_source_gap": single,
        }
        del models, parts
    return predictions, audits


def run(dataset, kind):
    ref = reference(dataset, kind)
    a, t, u, queries, controls, meta = anchor.reconstruct(dataset, kind, ref)
    estimates, audits = predict(
        a.records, t.records, closed_groups(t), u.records, queries
    )
    predictions = controls | estimates
    truth = [p in u.annotation for p in queries]
    scores = {k: evaluation.scores(truth, *v) for k, v in predictions.items()}
    draws = aligned(closed_groups(u), queries, truth, predictions, meta["stream"])
    intervals = evaluation.intervals(draws)
    for key in CONTROLS:
        compare(ref["scores"][key], scores[key])
        compare(ref["intervals"][key], intervals[key])
    for k, v in scores.items():
        if not all(
            math.isfinite(v[m]) and abs(v[m] - draws[k][0, j]) < 1e-10
            for j, m in enumerate(METRICS)
        ):
            raise ArithmeticError("score mismatch")
    diffs = contrasts(draws)
    return meta | {
        "protocol": "K2",
        "dataset": dataset,
        "frame": kind,
        "eligible": False,
        "publication": False,
        "abstain": True,
        "audit": audits,
        "scores": scores,
        "intervals": intervals,
        "differences": evaluation.intervals(diffs),
        "points": {
            k: dict(zip(METRICS, v[0].tolist(), strict=True)) for k, v in diffs.items()
        },
    }


if __name__ == "__main__":
    sys.excepthook = lambda kind, *_: print(
        "private K2 failure", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _msg, kind, *args, **kwargs: print(
        "K2 warning", kind.__name__, file=sys.stderr
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    parser.add_argument("frame", choices=FRAMES)
    args = parser.parse_args()
    start = perf_counter()
    report = run(args.dataset, args.frame)
    report.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    record = json.dumps(report, allow_nan=False)
    if len(record) > 262144:
        raise ValueError("excessive aggregate")
    print(record)
