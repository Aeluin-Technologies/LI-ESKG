"""Private K1 comparison on the exact twelve F4 frames. Aggregate outputs only."""

import argparse
import hashlib
import json
import math
import sys
import warnings
from itertools import combinations
from time import perf_counter

import numpy as np

from . import evaluation, fitted_frames
from .conditional_panel import FRAMES, compare
from .fitted_panel import EXTRA, _counts
from .forest_panel import frame
from .key_model import DEPTHS, RATES, Dictionary, fit, key, project
from .literal import PANELS
from .orbit import METRICS, SNAPSHOTS
from .public import DOMAINS, SPEC, structured
from .scale import limits, usage
from .sources import load_public
from .splits import closed_groups

REVISION = "a14f63bc74cc9ab6d8213ac69d5eea6309cfe799"
CONTROLS = ("prevalence", "splink")


def reference(dataset, kind):
    if (
        dataset not in PANELS
        or kind not in FRAMES
        or (kind != "original" and dataset not in EXTRA)
    ):
        raise ValueError("unapproved panel")
    label = "conditional_" + kind + "_" + dataset.replace("-", "_")
    raw = (SNAPSHOTS / (label + ".jsonl")).read_bytes()
    source = json.loads((SNAPSHOTS / "manifest.json").read_bytes())[REVISION[:7]]
    if (
        source["commit"] != REVISION
        or hashlib.sha256(raw).hexdigest() != source["sha256"][label]
    ):
        raise ValueError("unqualified control")
    old = json.loads(raw)
    if (
        old["protocol"] != "F4"
        or old["dataset"] != dataset
        or old["frame"] != kind
        or old["refusal"] is not None
        or old["eligible"] is not False
        or old["publication"] is not False
        or old["abstain"] is not True
    ):
        raise ValueError("wrong control")
    return old


def reconstruct(dataset, kind, old):
    train, test, _ = frame(dataset)
    a, t = fitted_frames.folds(train)
    if kind != "original":
        full = load_public(dataset)
        other = fitted_frames.additional(full, train, test)
        test = (
            other
            if kind == "additional"
            else fitted_frames.third(full, train, test, other)
        )
    stream = 100 * (1 + FRAMES.index(kind)) + list(DOMAINS).index(dataset)
    return prepare(train, a, t, test, stream, old)


def prepare(train, a, t, test, stream, old=None):
    """Apply the common evaluation frame and fit controls on the original train set."""
    queries = test.pairs()
    if queries != [
        (i, j)
        for i, j in combinations(range(len(test.records)), 2)
        if test.universe == "all_pairs"
        or test.records[i].source != test.records[j].source
    ]:
        raise ValueError("query order")
    metadata = {
        "selection": SPEC,
        "training": len(train.records),
        "roster": len(test.records),
        "units": len(set(closed_groups(test))),
        "universe": test.universe,
        "folds": {
            "dictionary": _counts(a),
            "labelled": _counts(t),
            "test": _counts(test),
        },
        "stream": stream,
        "resamples": evaluation.BOOT,
    }
    if old is not None:
        for k, v in metadata.items():
            compare(old[k], v)
    base = (len(train.annotation) + 1) / (len(train.pairs()) + 2)
    controls = {
        "prevalence": (np.full(len(queries), base), np.full(len(queries), 1 - base)),
        "splink": structured(train, test.records, queries, base),
    }
    return a, t, test, queries, controls, metadata


def contrasts(d):
    result = {}
    for rate in RATES:
        for i, j in (("33", "11"), ("33", "30"), ("33", "03"), ("66", "33")):
            result[f"{rate}_{i}_minus_{j}"] = d[rate + i] - d[rate + j]
        for x, y in DEPTHS:
            name = f"{rate}{x}{y}"
            result[name + "_minus_splink"] = d[name] - d["splink"]
            for margin in (2, 5):
                result[f"{name}_minus_splink_{margin}pct"] = (
                    d[name] - (1 + margin / 100) * d["splink"]
                )
    for x, y in DEPTHS:
        result[f"integrated_minus_fixed_{x}{y}"] = (
            d[f"integrated{x}{y}"] - d[f"fixed{x}{y}"]
        )
    if len(result) != 43:
        raise ValueError("lost contrast")
    return result


def aligned(groups, queries, truth, predictions, stream):
    """Reuse the two controls to check the ordering of paired bootstrap replicates."""
    draws = {}
    for rate in RATES:
        part = {
            k: v for k, v in predictions.items() if k in CONTROLS or k.startswith(rate)
        }
        if len(part) != 7:
            raise ValueError("incomplete prediction")
        current = evaluation.bootstrap(groups, queries, truth, part, stream=stream)
        for k, v in current.items():
            if (
                v.shape != (2001, 2)
                or not np.isfinite(v).all()
                or (k in draws and not np.max(abs(draws[k] - v)) < 1e-10)
            ):
                raise ArithmeticError("unaligned draws")
        draws.update(current)
    return draws


def predict(a, t, rows, queries):
    dictionary = Dictionary(a.records)
    training = project(t.records)
    labels = closed_groups(t)
    observed = project(rows)
    estimates = {}
    audits = {}
    for x, y in DEPTHS:
        for rate in RATES:
            name = f"{rate}{x}{y}"
            model = fit(dictionary, training, labels, observed, (x, y), rate)
            estimates[name] = model.pairs(queries)
            audits[name] = model.audit
    return estimates, audits


def support(a, rows, queries, truth):
    training = project(a.records)
    observed = project(rows)
    result = {}
    for d in DEPTHS:
        available = {key(x, d) for x in training}
        projected = [key(x, d) for x in observed]
        equal = [projected[i] == projected[j] for i, j in queries]
        result["".join(map(str, d))] = {
            "distinct": len(set(projected)),
            "novel": sum(x not in available for x in projected),
            "positive_equal": sum(
                eq and match for eq, match in zip(equal, truth, strict=True)
            ),
            "negative_equal": sum(
                eq and not match for eq, match in zip(equal, truth, strict=True)
            ),
        }
    return result


def run(dataset, kind):
    old = reference(dataset, kind)
    a, t, u, queries, controls, metadata = reconstruct(dataset, kind, old)
    estimates, audits = predict(a, t, u.records, queries)
    predictions = controls | estimates
    truth = [p in u.annotation for p in queries]
    scores = {
        name: evaluation.scores(truth, *pred) for name, pred in predictions.items()
    }
    draws = aligned(closed_groups(u), queries, truth, predictions, metadata["stream"])
    for k, s in scores.items():
        if not all(
            math.isfinite(s[m]) and abs(s[m] - draws[k][0, j]) < 1e-10
            for j, m in enumerate(METRICS)
        ):
            raise ArithmeticError("score mismatch")
    intervals = evaluation.intervals(draws)
    for k in CONTROLS:
        compare(old["scores"][k], scores[k])
        compare(old["intervals"][k], intervals[k])
    differences = contrasts(draws)
    return metadata | {
        "dataset": dataset,
        "frame": kind,
        "protocol": "K1",
        "eligible": False,
        "publication": False,
        "abstain": True,
        "audit": audits,
        "missing": [sum(r.text[i] is None for r in u.records) for i in range(2)],
        "truncated": [
            sum(len(r.text[i] or "") > 6 for r in u.records) for i in range(2)
        ],
        "support": support(a, u.records, queries, truth),
        "scores": scores,
        "intervals": intervals,
        "differences": evaluation.intervals(differences),
        "points": {
            k: dict(zip(METRICS, v[0].tolist(), strict=True))
            for k, v in differences.items()
        },
    }


if __name__ == "__main__":
    sys.excepthook = lambda kind, *_: print(
        "private K1 failure", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _msg, kind, *args, **kwargs: print(
        "K1 warning", kind.__name__, file=sys.stderr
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
