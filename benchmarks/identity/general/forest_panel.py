"""Private F1 worker. Evaluation never supplies held-out labels to inference."""

import argparse
import hashlib
import json
import math
import sys
import warnings
from itertools import combinations
from time import perf_counter

import numpy as np

from . import evaluation, forest
from .literal import PANELS
from .orbit import METRICS, SNAPSHOTS
from .public import DOMAINS, SPEC, _legacy, structured
from .scale import limits, usage
from .sources import DATA, Population, load_public
from .splits import closed_groups, split_by_component


def frame(dataset: str) -> tuple[Population, Population, dict]:
    """Admit only the six disjoint splits used in the frozen comparison."""
    if dataset not in PANELS:
        raise ValueError("unapproved panel")
    label = "literal_" + dataset.replace("-", "_")
    manifest = json.loads((SNAPSHOTS / "manifest.json").read_text())["1ce6680"]
    raw = (SNAPSHOTS / (label + ".jsonl")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"][label]:
        raise ValueError("changed reference")
    frozen = json.loads(raw)
    if dataset in DATA:
        train, test = split_by_component(load_public(dataset))
        if {r.key for r in train.records}.intersection(r.key for r in test.records):
            raise ValueError("training overlap")
    else:
        train, test, _ = _legacy(dataset)
    if (
        frozen["protocol"] != "L1"
        or frozen["dataset"] != dataset
        or not 2 <= len(test.records) == frozen["roster"] <= forest.MAX_ROWS
        or not 2 <= len(train.records) == frozen["training"] <= forest.MAX_ROWS
        or test.universe != frozen["universe"]
        or train.universe != test.universe
        or test.universe not in ("all_pairs", "cross_source")
        or train.splits
        or test.splits
    ):
        raise ValueError("changed distribution")
    return train, test, frozen


def evaluate(dataset: str) -> dict:
    """Compare fitted channels against paired fixed predictions, without selection."""
    train, test, frozen = frame(dataset)
    n = len(test.records)
    design = forest.orders(n)
    queries = test.pairs()
    units = closed_groups(test)
    if (
        len(set(units)) != frozen["units"]
        or not 0 < len(test.annotation) < len(queries) <= 130816
        or queries
        != [
            (i, j)
            for i, j in combinations(range(n), 2)
            if test.universe == "all_pairs"
            or test.records[i].source != test.records[j].source
        ]
    ):
        raise ValueError("unverified queries")
    model = forest.fit(train)
    rows = forest.project(test.records)
    base = (len(train.annotation) + 1) / (len(train.pairs()) + 2)
    predictions = {
        "prevalence": (np.full(len(queries), base), np.full(len(queries), 1 - base)),
        "splink": structured(train, test.records, queries, base),
    }
    truth = [pair in test.annotation for pair in queries]
    for name, pred in predictions.items():
        scores = evaluation.scores(truth, *pred)
        control = frozen["scores"][name]
        if (
            scores["n"] != control["n"]
            or scores["positive"] != control["positive"]
            or not all(
                isinstance(scores[k], float) and abs(scores[k] - control[k]) < 1e-10
                for k in METRICS
            )
        ):
            raise ValueError("control mismatch")

    diagnostics = {}
    for name, pi in (("independent", model.independent), ("joint", model.joint)):
        start = perf_counter()
        predictions[name], diagnostics[name] = forest.solve(
            model, rows, design, queries, pi
        )
        diagnostics[name]["solve_seconds"] = perf_counter() - start

    stream = 100 + list(DOMAINS).index(dataset)
    draws = evaluation.bootstrap(units, queries, truth, predictions, stream=stream)
    differences = {
        "joint_minus_" + name: draws["joint"] - draws[name]
        for name in predictions
        if name != "joint"
    }
    scores = {name: evaluation.scores(truth, *p) for name, p in predictions.items()}
    for name, metrics in scores.items():
        if not all(
            math.isfinite(metrics[k]) and abs(metrics[k] - draws[name][0, i]) < 1e-10
            for i, k in enumerate(METRICS)
        ):
            raise ArithmeticError("inconsistent scores")
    return {
        "dataset": dataset,
        "protocol": "F1",
        "selection": SPEC,
        "seed": forest.SEED,
        "training": len(train.records),
        "complete_training_links": model.complete,
        "roster": n,
        "units": len(set(units)),
        "universe": test.universe,
        "stream": stream,
        "resamples": evaluation.BOOT,
        "recurrence_terms": 4 * len(design) * sum(i * i for i in range(n)),
        "scores": scores,
        "intervals": evaluation.intervals(draws),
        "differences": evaluation.intervals(differences),
        "diagnostics": diagnostics,
        "eligible": False,
        "abstain": True,
        "publication": False,
    }


if __name__ == "__main__":
    sys.excepthook = lambda kind, *_: print(
        "private F1 failure", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _msg, kind, *args, **kwargs: print(
        "F1 warning", kind.__name__, file=sys.stderr
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    key = parser.parse_args().dataset
    start = perf_counter()
    report = evaluate(key)
    report.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    print(json.dumps(report, allow_nan=False))
