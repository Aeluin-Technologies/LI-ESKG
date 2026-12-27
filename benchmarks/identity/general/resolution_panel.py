"""Private K3 contrasts with frozen K2 inputs and evaluations."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np

from . import evaluation
from . import nested_panel as k2
from .conditional_panel import FRAMES, compare
from .key_model import Dictionary
from .literal import PANELS
from .nested_model import PROJECTIONS, design
from .orbit import METRICS, SNAPSHOTS
from .resolution_oracle import output
from .scale import limits, usage
from .source_resolution import evaluate
from .splits import closed_groups

REVISION = "418c0610bcdf85069b48d4d7edecc728d3dbc3aa"


def reference(dataset, kind):
    prior = k2.reference(dataset, kind)
    name = "nested_" + kind + "_" + dataset.replace("-", "_")
    raw = (SNAPSHOTS / (name + ".jsonl")).read_bytes()
    pin = json.loads((SNAPSHOTS / "manifest.json").read_bytes())[REVISION[:7]]
    if (
        pin["commit"] != REVISION
        or hashlib.sha256(raw).hexdigest() != pin["sha256"][name]
    ):
        raise ValueError("unverified control")
    r = json.loads(raw)
    if (
        r["protocol"] != "K2"
        or r["eligible"] is not False
        or r["publication"] is not False
        or r["abstain"] is not True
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
        compare(prior[field], r[field])
    for key in k2.CONTROLS:
        for field in ("scores", "intervals"):
            compare(prior[field][key], r[field][key])
    return r


def predictions(a, t, labels, u, queries):
    """Only unlabelled U rows enter estimation and sensitivity analysis."""
    q = Dictionary(a)
    results, diagnostics = {}, {}
    for axis, depth in PROJECTIONS.items():
        d = design(q, t, labels, u, depth)
        cut, joint, control, audit = evaluate(d, queries)
        results[axis + "_cut"] = tuple(cut.baseline.tails.T)
        results[axis + "_joint"] = control
        diagnostics[axis] = audit
        del cut, joint
    return results, diagnostics


def check_controls(old, audit, scores, intervals):
    for axis, values in audit.items():
        cells = old["audit"][axis]["cells"]
        for k, r in values["native"].items():
            compare({m: cells[k][m] for m in r}, r)
        for tag, stage in (("cut", "training"), ("joint", "prediction")):
            compare(cells["hierarchical"][stage + "_logs"], values[tag]["logs"])
            compare(
                cells["hierarchical"][stage + "_moments"][0], values[tag]["mean"][:2]
            )
    for previous, current in [
        ("splink", "splink"),
        ("prevalence", "prevalence"),
        ("first_hierarchical", "first_joint"),
        ("second_hierarchical", "second_joint"),
    ]:
        compare(old["scores"][previous], scores[current])
        compare(old["intervals"][previous], intervals[current])


def contrasts(draws):
    result = {}
    for axis in PROJECTIONS:
        arm = axis + "_cut"
        result[arm + "_minus_joint"] = draws[arm] - draws[axis + "_joint"]
        for tag, m in (("", 1.0), ("_2pct", 1.02), ("_5pct", 1.05)):
            result[arm + "_minus_splink" + tag] = draws[arm] - m * draws["splink"]
    return result


def run(dataset, kind):
    start = perf_counter()
    old = reference(dataset, kind)
    a, t, u, queries, controls, meta = k2.anchor.reconstruct(dataset, kind, old)
    estimates, audit = predictions(
        a.records, t.records, closed_groups(t), u.records, queries
    )
    fits = controls | estimates
    truth = [p in u.annotation for p in queries]
    scores = {name: evaluation.scores(truth, *v) for name, v in fits.items()}
    draws = evaluation.bootstrap(
        closed_groups(u), queries, truth, fits, stream=meta["stream"]
    )
    if len(fits) != 6 or draws.keys() != fits.keys():
        raise ValueError("missing fit")
    intervals = evaluation.intervals(draws)
    check_controls(old, audit, scores, intervals)
    differences = contrasts(draws)
    if len(differences) != 8:
        raise ValueError("missing contrast")
    for values in (draws | differences).values():
        if values.shape != (2001, 2) or not np.isfinite(values).all():
            raise ArithmeticError("invalid bootstrap")
    for key, v in draws.items():
        if not all(
            abs(scores[key][k] - v[0, m]) < 1e-10 for m, k in enumerate(METRICS)
        ):
            raise ArithmeticError("unaligned point scores")
    return meta | {
        "protocol": "K3",
        "dataset": dataset,
        "frame": kind,
        "eligible": False,
        "publication": False,
        "abstain": True,
        "worker": limits(),
        "usage": usage(),
        "seconds": perf_counter() - start,
        "audit": audit,
        "scores": scores,
        "intervals": intervals,
        "differences": evaluation.intervals(differences),
        "points": {
            k: dict(zip(METRICS, x[0].tolist(), strict=True))
            for k, x in differences.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PANELS)
    parser.add_argument("frame", choices=FRAMES)
    args = parser.parse_args()
    output(lambda: run(args.dataset, args.frame))
