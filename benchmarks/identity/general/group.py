"""Paired transition-kernel comparison on the frozen private L1 law."""

from __future__ import annotations

import argparse
import json
import random
import sys
from time import perf_counter, process_time

import licorne
import numpy as np

from . import evaluation
from .literal import PANELS, SEED, STUDY, precision, prefixes, summarize
from .posterior import diagnose, tails
from .public import DOMAINS, SPEC, _legacy
from .scale import limits, usage
from .sources import DATA, Population, load_public
from .splits import closed_groups, split_by_component

BUDGET = STUDY | {"work": 10**12}


def contrast(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Withhold paired comparisons if either corresponding loss is nonfinite."""
    return np.subtract(
        left,
        right,
        out=np.full_like(left, np.nan),
        where=np.isfinite(left) & np.isfinite(right),
    )


def compare(train: Population, test: Population, dataset: str) -> dict:
    """Compare two passes on identical folds, query order and initial states."""
    queries = test.pairs()
    units = closed_groups(test)
    closed_groups(train)
    selection = sorted(
        random.Random(SEED).sample(range(len(queries)), min(32, len(queries)))
    )
    corpus = {"training": prefixes(train.records), "rows": prefixes(test.records)}
    request = {
        "selection": SPEC,
        "method": "collapsed",
        "budget": BUDGET,
        "law": {"LiteralUrnV1": corpus},
        "queries": queries,
        "monitor": selection,
    }
    diagnostics = {}
    predictions = {}
    for arm in ("GG", "FG"):
        start, cpu = perf_counter(), process_time()
        report = json.loads(
            licorne.general_study_v1(
                json.dumps(request | {"schedule": arm}, allow_nan=False)
            )
        )
        elapsed, cost = perf_counter() - start, process_time() - cpu
        counts = report["comparison"]
        if (
            report["publishable"]
            or report["origin"] != "private_study_v1"
            or counts["schedule"] != arm
            or len(counts["updates"]) != 5
            or any(
                not 0 <= c <= n
                for c, n in zip(counts["changes"], counts["updates"], strict=True)
            )
            or not 0 <= counts["gaps"] <= len(queries)
            or (counts["gaps"] > 0) != (report["max_gap"] > 0.10)
        ):
            raise ValueError("invalid study response")
        raw = diagnose(report, queries, 4, selection[:8], selection[8:])
        metrics = raw.pop("metrics")
        sides = precision(report, selection)
        diagnostics[arm] = {
            "counts": counts,
            "binary_and_structure": raw | summarize(list(metrics.values())),
            "structural": {k: metrics[k] for k in ("blocks", "largest", "target")},
            "conditional_sides": sides,
            "solve_and_wire_seconds": elapsed,
            "solve_and_wire_cpu_seconds": cost,
            "conditional_pairs_below_uniform_step": int(
                np.count_nonzero(
                    np.minimum(report["probabilities"], report["complements"])
                    < 2.0**-53
                )
            ),
            "solver_work": report["work"],
            "solver_bytes": report["bytes"],
            "status": "passed"
            if raw["status"] == "passed" and sides["passed"] == sides["checked"]
            else "indeterminate",
        }
        predictions[arm + "_empirical"] = tails(report, queries)
        predictions[arm + "_conditional"] = tuple(
            np.asarray(report[k]) for k in ("probabilities", "complements")
        )
    truth = [q in test.annotation for q in queries]
    draws = evaluation.bootstrap(
        units, queries, truth, predictions, stream=100 + list(DOMAINS).index(dataset)
    )
    return {
        "protocol": "G1",
        "dataset": dataset,
        "selection": SPEC,
        "budget": BUDGET,
        "training": len(train.records),
        "roster": len(units),
        "units": len(set(units)),
        "queries": len(queries),
        "universe": test.universe,
        "scores": {
            k: evaluation.scores(truth, *pred) for k, pred in predictions.items()
        },
        "intervals": evaluation.intervals(draws),
        "fg_minus_gg": evaluation.intervals(
            {
                key: contrast(draws["FG_" + key], draws["GG_" + key])
                for key in ("conditional", "empirical")
            }
        ),
        "diagnostics": diagnostics,
        "abstain": True,
        "publication": False,
        "eligible": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    key = parser.parse_args().dataset
    start = perf_counter()
    if key in DATA:
        train, test = split_by_component(load_public(key))
    else:
        train, test, _ = _legacy(key)
    result = compare(train, test, key)
    result.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private G1 worker failed", file=sys.stderr)
    main()
