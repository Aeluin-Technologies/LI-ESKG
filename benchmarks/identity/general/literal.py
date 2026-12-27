"""L1 public-panel supplement. Release aggregates only and never select a model."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from time import perf_counter

import licorne
import numpy as np

from . import evaluation
from .posterior import diagnose, tails, trace
from .projection import fit
from .public import BUDGET, DOMAINS, SPEC, _legacy, _v1, structured
from .scale import limits, usage
from .sources import DATA, Population, Row, load_public
from .splits import closed_groups, split_by_component

SEED = 20261228
STUDY = BUDGET | {"seed": SEED}
PANELS = ("sn", "restaurant", "cora", "abt-buy", "amazon-google", "dblp-acm")


def prefixes(rows: tuple[Row, ...]) -> list[list[str | None]]:
    """Project exactly the first three scalars, preserving empty reports."""
    return [[None if x is None else x[:3] for x in r.text] for r in rows]


def audit(training, rows: tuple[Row, ...]) -> list[dict]:
    """Only field-level coverage is observable outside this worker."""
    result = []
    for field in range(2):
        known = {r[field] for r in training if r[field] is not None}
        values = [r.text[field] for r in rows if r.text[field] is not None]
        result.append(
            {
                "missing": len(rows) - len(values),
                "truncated": sum(len(x) > 3 for x in values),
                "novel": sum(x[:3] not in known for x in values),
            }
        )
    return result


def summarize(metrics: list[dict]) -> dict:
    """Include extrema for estimable components even when other components veto."""
    return {
        "checked": len(metrics),
        "passed": sum(bool(x["valid"]) for x in metrics),
        "failures": dict(Counter(x["reason"] for x in metrics if not x["valid"])),
        "defined_extrema": {
            name: (min if name in ("tail", "bulk") else max)(
                (float(x[name]) for x in metrics if name in x), default=None
            )
            for name in ("rank", "folded", "bulk", "tail", "mcse", "gap")
        },
    }


def precision(report: dict, indices: list[int]) -> dict:
    """Screen both conditional tail series without replacing binary diagnostics."""
    chains, draws = STUDY["chains"], STUDY["draws"]
    if (
        not 1 <= len(indices) <= 32
        or sorted(set(indices)) != indices
        or indices[0] < 0
        or indices[-1] >= len(report["probabilities"])
    ):
        raise ValueError("invalid study monitors")
    values = np.asarray(report["conditional"], dtype=float)
    if (
        values.shape != (chains * draws * len(indices), 2)
        or not np.isfinite(values).all()
        or (values <= 0).any()
        or np.max(np.abs(values.sum(axis=1) - 1)) >= 1e-10
    ):
        raise ValueError("invalid conditional traces")
    samples = values.reshape(chains, draws, len(indices), 2)
    metrics = []
    for side, name in enumerate(("probabilities", "complements")):
        expected = np.asarray(report[name])[indices]
        if not np.all(
            np.abs(samples[:, :, :, side].mean(axis=(0, 1)) - expected) < 1e-10
        ):
            raise ValueError("conditional estimator mismatch")
        for ordinal in range(len(indices)):
            x = samples[:, :, ordinal, side]
            gap = float(np.ptp(x.mean(axis=1)))
            entry = trace(x, 0.01 if ordinal < 8 else 0.025)
            if gap > 0.10:
                entry.update(valid=False, reason=entry["reason"] or "gap")
            metrics.append(entry | {"gap": gap})
    return summarize(metrics)


def evaluate(train: Population, test: Population, dataset: str) -> dict:
    """Pair every estimator and baseline on one common entity bootstrap."""
    queries = test.pairs()
    units = closed_groups(test)
    closed_groups(train)
    selection = sorted(
        random.Random(SEED).sample(range(len(queries)), min(32, len(queries)))
    )
    training = prefixes(train.records)
    corpus = {"training": training, "rows": prefixes(test.records)}
    projection, _ = fit(train, test.records)
    base = (len(train.annotation) + 1) / (len(train.pairs()) + 2)
    predictions = {
        "prevalence": (np.full(len(queries), base), np.full(len(queries), 1 - base)),
        "splink": structured(train, test.records, queries, base),
    }
    diagnostics = {}
    for name, law in (
        ("v1", None),
        ("v2", {"TrajectoryV2": projection}),
        ("iid", {"LiteralRedrawV1": corpus}),
        ("urn", {"LiteralUrnV1": corpus}),
    ):
        start = perf_counter()
        if law is None:
            report = _v1(train, test.records, queries, budget=STUDY)
        else:
            data = {
                "selection": SPEC,
                "method": "collapsed",
                "budget": STUDY,
                "law": law,
                "queries": queries,
                "monitor": selection,
            }
            report = json.loads(
                licorne.general_study_v1(json.dumps(data, allow_nan=False))
            )
            if report["publishable"] or report["origin"] != "private_study_v1":
                raise ValueError("unexpected study output")
        elapsed = perf_counter() - start
        raw = diagnose(report, queries, 4, selection[:8], selection[8:])
        if "metrics" not in raw:
            raise ValueError("incomplete diagnostics")
        details = summarize(list(raw.pop("metrics").values()))
        diagnostics[name] = {
            "binary_and_structure": raw | details,
            "conditional_sides": precision(report, selection) if law else None,
            "solve_and_wire_seconds": elapsed,
            "conditional_pairs_below_uniform_step": int(
                np.count_nonzero(
                    np.minimum(report["probabilities"], report["complements"])
                    < 2.0**-53
                )
            ),
            "solver_work": report.get("work"),
            "solver_bytes": report.get("bytes"),
        }
        predictions[name + "_empirical"] = tails(report, queries)
        predictions[name + "_conditional"] = tuple(
            np.asarray(report[k]) for k in ("probabilities", "complements")
        )
    truth = [q in test.annotation for q in queries]
    scores = {
        name: evaluation.scores(truth, *pred) for name, pred in predictions.items()
    }
    draws = evaluation.bootstrap(
        units, queries, truth, predictions, stream=100 + list(DOMAINS).index(dataset)
    )
    paired = {
        "urn_minus_" + name: draws["urn_conditional"] - draws[name]
        for name in (
            "iid_conditional",
            "v2_conditional",
            "v1_conditional",
            "splink",
            "prevalence",
        )
    }
    for model in ("urn", "iid", "v1", "v2"):
        paired[model + "_conditional_minus_empirical"] = (
            draws[model + "_conditional"] - draws[model + "_empirical"]
        )
    return {
        "dataset": dataset,
        "protocol": "L1",
        "budget": STUDY,
        "selection": SPEC,
        "training": len(training),
        "roster": len(units),
        "units": len(set(units)),
        "universe": test.universe,
        "prefix_fields": audit(training, test.records),
        "scores": scores,
        "intervals": evaluation.intervals(draws),
        "conditional_differences": evaluation.intervals(paired),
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
    result = evaluate(train, test, key)
    result.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private L1 worker failed", file=sys.stderr)
    main()
