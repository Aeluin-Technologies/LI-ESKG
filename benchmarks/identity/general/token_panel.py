"""Private F2 worker. Fixed report projection, frozen panels and paired controls."""

import argparse
import hashlib
import json
import math
import sys
import warnings
from itertools import combinations
from time import perf_counter

import numpy as np

from . import evaluation, forest, token_copy
from .forest_panel import frame
from .literal import PANELS
from .orbit import METRICS, SNAPSHOTS
from .public import DOMAINS, SPEC, structured
from .scale import limits, usage
from .splits import closed_groups


def reference(dataset: str) -> dict:
    """Pin the preceding order experiment before scoring the same panels."""
    label = "forest_" + dataset.replace("-", "_")
    entry = json.loads((SNAPSHOTS / "manifest.json").read_text())["674d2dc"]
    raw = (SNAPSHOTS / (label + ".jsonl")).read_bytes()
    if (
        entry["commit"] != "674d2dc5d76988ea5c1a1b3889d8e60c6dad8636"
        or hashlib.sha256(raw).hexdigest() != entry["sha256"][label]
    ):
        raise ValueError("changed reference")
    return json.loads(raw)


def check_control(scores: dict, control: dict) -> None:
    """Reject changes to the report denominator or a frozen benchmark."""
    if any(scores[k] != control[k] for k in ("n", "positive")) or any(
        not abs(scores[k] - control[k]) < 1e-10
        for k in (*METRICS, "ece", "average_precision")
    ):
        raise ValueError("control mismatch")


def contrasts(draws: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Take differences on each paired draw, including the point estimate."""
    out = {
        "overlap_minus_equality": draws["overlap"] - draws["equality"],
        "joint_minus_overlap": draws["joint"] - draws["overlap"],
    }
    for arm in token_copy.ARMS:
        key = arm + "_minus_splink"
        out[key] = draws[arm] - draws["splink"]
        for margin in (2, 5):
            out[f"{key}_{margin}pct"] = (
                draws[arm] - (1 + margin / 100) * draws["splink"]
            )
    return out


def evaluate(dataset: str) -> dict:
    """Evaluate every prespecified arm. Never route on a held-out score."""
    train, test, literal = frame(dataset)
    frozen = reference(dataset)
    n = len(test.records)
    design = forest.orders(n)
    queries = test.pairs()
    units = closed_groups(test)
    fixed = {
        "dataset": dataset,
        "selection": SPEC,
        "seed": forest.SEED,
        "training": len(train.records),
        "roster": n,
        "units": len(set(units)),
        "universe": test.universe,
        "stream": 100 + list(DOMAINS).index(dataset),
        "resamples": evaluation.BOOT,
    }
    if (
        frozen["protocol"] != "F1"
        or any(frozen[k] != v for k, v in fixed.items())
        or len(design) != frozen["diagnostics"]["joint"]["orders"]
        or fixed["units"] != literal["units"]
        or not 0 < len(test.annotation) < len(queries) <= 130816
        or queries
        != [
            (i, j)
            for i, j in combinations(range(n), 2)
            if test.universe == "all_pairs"
            or test.records[i].source != test.records[j].source
        ]
    ):
        raise ValueError("changed population")
    data, audit = token_copy.request(train, test.records)
    base = (len(train.annotation) + 1) / (len(train.pairs()) + 2)
    predictions = {
        "prevalence": (np.full(len(queries), base), np.full(len(queries), 1 - base)),
        "splink": structured(train, test.records, queries, base),
    }
    truth = [pair in test.annotation for pair in queries]
    for name, pred in predictions.items():
        scores = evaluation.scores(truth, *pred)
        for ref in (literal, frozen):
            check_control(scores, ref["scores"][name])

    diagnostics = {}
    charges = None
    for name in token_copy.ARMS:
        start = perf_counter()
        w, root, meta = token_copy.channel(data | {"arm": name})
        if meta["linked"] != frozen["complete_training_links"] or (
            charges is not None and meta != charges
        ):
            raise ValueError("inconsistent channel frame")
        charges = meta
        predictions[name], diagnostics[name] = token_copy.solve(
            w, root, design, queries
        )
        del w
        diagnostics[name]["solve_seconds"] = perf_counter() - start

    draws = evaluation.bootstrap(
        units, queries, truth, predictions, stream=fixed["stream"]
    )
    scores = {name: evaluation.scores(truth, *p) for name, p in predictions.items()}
    for name, metrics in scores.items():
        if not np.isfinite(draws[name]).all() or not all(
            math.isfinite(metrics[k]) and abs(metrics[k] - draws[name][0, i]) < 1e-10
            for i, k in enumerate(METRICS)
        ):
            raise ArithmeticError("inconsistent scores")
    intervals = evaluation.intervals(draws)
    for name in ("prevalence", "splink"):
        for metric in METRICS:
            bounds = frozen["intervals"][name][metric]
            current = intervals[name][metric]
            if bounds["valid"] != current["valid"] or not all(
                abs(x - y) < 1e-10
                for x, y in zip(bounds["interval"], current["interval"], strict=True)
            ):
                raise ValueError("changed control interval")
    differences = contrasts(draws)
    return fixed | {
        "protocol": "F2",
        "projection": audit,
        "per_arm": charges,
        "recurrence_terms": 2
        * len(token_copy.ARMS)
        * len(design)
        * sum(i * i for i in range(n)),
        "scores": scores,
        "intervals": intervals,
        "differences": evaluation.intervals(differences),
        "points": {
            k: dict(zip(METRICS, v[0].tolist(), strict=True))
            for k, v in differences.items()
        },
        "diagnostics": diagnostics,
        "eligible": False,
        "abstain": True,
        "publication": False,
    }


if __name__ == "__main__":
    sys.excepthook = lambda kind, *_: print(
        "private F2 failure", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _msg, kind, *args, **kwargs: print(
        "F2 warning", kind.__name__, file=sys.stderr
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    key = parser.parse_args().dataset
    start = perf_counter()
    report = evaluate(key)
    report.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    print(json.dumps(report, allow_nan=False))
