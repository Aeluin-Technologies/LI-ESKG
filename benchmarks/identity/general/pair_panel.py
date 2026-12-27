"""Private paired monitor audit on six unchanged typed L1 panels."""

import argparse
import json
import random
import sys
from itertools import combinations
from time import perf_counter

import licorne
import numpy as np

from . import evaluation
from .forest_panel import frame
from .literal import PANELS, SEED, STUDY, precision, summarize
from .pair_condition import integrate
from .pair_diagnostics import screen
from .posterior import diagnose, tails
from .projection import fit
from .public import SPEC
from .scale import limits, usage
from .splits import closed_groups


def matches(a, b) -> bool:
    """Check all endpoints, including explicit infinite losses and undefined slopes."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(
            matches(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, float):
        return abs(a - b) < 1e-10
    return a == b


def difference(a: np.ndarray, b: np.ndarray) -> dict:
    delta = np.abs(a - b)
    return {
        "mean": float(delta.mean()),
        "max": float(delta.max()),
        "above_01": int((delta > 0.1).sum()),
    }


def panel(dataset: str) -> dict:
    train, test, frozen = frame(dataset)
    n = len(test.records)
    queries = test.pairs()
    if (
        STUDY != frozen["budget"]
        or SPEC != frozen["selection"]
        or len(set(closed_groups(test))) != frozen["units"]
        or queries
        != [
            (i, j)
            for i, j in combinations(range(n), 2)
            if test.universe == "all_pairs"
            or test.records[i].source != test.records[j].source
        ]
    ):
        raise ValueError("unapproved design")
    monitor = sorted(random.Random(SEED).sample(range(len(queries)), 32))
    projection, _ = fit(train, test.records)
    data = {
        "selection": SPEC,
        "method": "collapsed",
        "budget": STUDY,
        "law": {"TrajectoryV2": projection},
        "queries": queries,
        "monitor": monitor,
    }
    start = perf_counter()
    run = json.loads(licorne.general_study_v1(json.dumps(data, allow_nan=False)))
    elapsed = perf_counter() - start
    if (
        run["origin"] != "private_study_v1"
        or run["publishable"] is not False
        or len(run["worlds"]) != 1024
    ):
        raise ValueError("unexpected study")
    gate = diagnose(run, queries, 4, monitor[:8], monitor[8:])
    original = gate | summarize(list(gate["metrics"].values()))
    del original["metrics"]
    within = precision(run, monitor)
    control = frozen["diagnostics"]["v2"]
    if (
        not matches(original, control["binary_and_structure"])
        or not matches(within, control["conditional_sides"])
        or original["status"] != "indeterminate"
    ):
        raise ArithmeticError("changed controls")
    truth = [q in test.annotation for q in queries]
    old = {
        "empirical": np.asarray(tails(run, queries)),
        "conditional": np.array([run["probabilities"], run["complements"]]),
    }
    for name, pred in old.items():
        score = evaluation.scores(truth, *pred)
        if not matches(
            json.loads(json.dumps(score, allow_nan=False)),
            frozen["scores"]["v2_" + name],
        ):
            raise ArithmeticError("changed all-query scores")
    estimates = {k: v[:, monitor] for k, v in old.items()}
    result = {
        "dataset": dataset,
        "protocol": "X3",
        "roster": n,
        "queries": len(queries),
        "monitor_count": len(monitor),
        "critical": 8,
        "budget": STUDY,
        "selection": SPEC,
        "controls_reproduced": True,
        "original": original,
        "within": within,
        "sampler_seconds": elapsed,
        "status": "indeterminate",
        "publication": False,
        "eligible": False,
        "abstain": True,
    }
    start = perf_counter()
    try:
        series = integrate(
            {"projection": projection, "selection": SPEC},
            run["worlds"],
            [queries[i] for i in monitor],
        )
    except ValueError:
        result.update(refused=True, processing_seconds=perf_counter() - start)
    else:
        result.update(
            refused=False,
            processing_seconds=perf_counter() - start,
            diagnostics=screen(series, None),
        )
        estimates["joint"] = series.mean(axis=0).T
    result.update(
        zero_tails={name: int((v == 0).sum()) for name, v in estimates.items()},
        differences={
            a + "_vs_" + b: difference(estimates[a][0], estimates[b][0])
            for a, b in combinations(estimates, 2)
        },
    )
    return result


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private X3 panel failed", file=sys.stderr)
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    start = perf_counter()
    report = panel(parser.parse_args().dataset)
    report.update(worker=limits(), seconds=perf_counter() - start, usage=usage())
    print(json.dumps(report, allow_nan=False))
