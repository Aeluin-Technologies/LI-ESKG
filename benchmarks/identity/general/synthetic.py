"""Run one preregistered M1 control. Emit only population-level summaries.

Run as python -m general.synthetic N with N in 1..16. Every exact replicate
has one score per eligible pair. No retrieval event influences inference.
Bootstrap units are whole independent replicates. This preserves within-
replicate dependencies, including multiple pairs involving one entity.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from math import fsum
from statistics import fmean

import numpy as np
from scipy.special import roots_jacobi

from .channel_oracle import Tails, baseline, binder, design, solve
from .evaluation import action_curve, partition, scores
from .retrieval import synthetic
from .simulation import Population, Projection, generate, projection, recovery


def estimated(train: Population, test: Population) -> Projection:
    """Independent synthetic branch audit, separate from the M4 stream.

    For control 2 estimate latent equality with a uniform Beta prior using
    one truth per training entity. For 6 estimate the shared failure rate
    from verified row quality. Four-point quadrature integrates likelihood
    polynomials through degree seven. An eight-row problem can have degree
    eight, so this is a finite approximation, with no promotion claim.
    """
    if not (
        train.scenario == test.scenario
        and train.replicate == test.replicate
        and test.track == "exact"
        and train.track == "panel"
    ):
        raise ValueError("unmatched control")
    transfer = train.scenario in (7, 11)
    required = ("transfer_train", "transfer_test") if transfer else ("train", "test")
    if (train.split, test.split) != required:
        raise ValueError("audit must precede evaluation")
    if train.scenario == 2:
        groups = {g: t.initial for g, t in zip(train.gold, train.truth, strict=True)}
        positives = sum(x == y for x, y, _ in groups.values())
        count = len(groups)
    elif train.scenario == 6:
        positives = sum(t.bad for t in train.truth)
        count = len(train.truth)
    elif transfer:
        # Learn one good-regime redraw rate from a single observed field
        # on the old source or epoch. Assume exchangeability for transfer.
        trials = [t.redraw[0] for t in train.truth if not t.absent[0] and not t.bad]
        positives = sum(trials)
        count = len(trials)
    else:
        raise ValueError("unsupported audit")
    if not 0 < count <= 512:
        raise ValueError("incomplete audit")
    nodes, weights = roots_jacobi(4, count - positives, positives)
    model = projection(test)
    base = model["scenarios"].pop()
    for node, weight in zip(nodes, weights / weights.sum(), strict=True):
        parameter = float((node + 1) / 2)
        alternative = deepcopy(base)
        alternative["weight"] = float(weight)
        if train.scenario == 2:
            alternative["prior"] = [
                parameter / 16 if j // 16 == (j // 4) % 4 else (1 - parameter) / 48
                for j in range(64)
            ]
        elif train.scenario == 6:
            alternative["channel_scenario"]["sources"] = [
                {
                    "error": [0.05] * 3,
                    "absence": [0.05] * 3,
                    "bad": parameter,
                    "stale": 0.0,
                }
                for _ in range(2)
            ]
        else:
            # At time zero staleness has no observable effect. Predict
            # current values under a declared no-staleness assumption.
            alternative["channel_scenario"]["sources"] = [
                {
                    "error": [parameter] * 3,
                    "absence": [0.05] * 3,
                    "bad": 0.0,
                    "stale": 0.0,
                }
                for _ in range(2)
            ]
        model["scenarios"].append(alternative)
    return model


def bootstrap(first: list[float], second: list[float]) -> dict[str, object]:
    """Paired percentile intervals. Never drop failed or infinite losses."""
    if len(first) != 100 or len(second) != 100:
        raise ValueError("incomplete bootstrap")
    data = np.asarray((first, second), dtype=float)
    if not np.isfinite(data).all() or np.any(data < 0) or np.any(data[0] <= 0):
        return {"relative_gain": None, "gain_ci95": None, "status": "indeterminate"}
    rng = np.random.default_rng(20261227)
    indices = rng.integers(0, 100, size=(2000, 100))
    a, b = data[:, indices].mean(axis=-1)

    def interval(values: np.ndarray) -> list[float]:
        return np.quantile(values, [0.025, 0.975]).tolist()

    return {
        "relative_gain": float(1 - data[1].mean() / data[0].mean()),
        "gain_ci95": interval(1 - b / a),
        "first_ci95": interval(a),
        "second_ci95": interval(b),
        "status": "paired_replicates",
    }


class Summary:
    """Aggregate all exact evaluation pairs and retain paired scores privately."""

    def __init__(self) -> None:
        self.truth: list[bool] = []
        self.p: list[float] = []
        self.q: list[float] = []
        self.losses: list[float] = []
        self.briers: list[float] = []
        self.risks: list[float] = []
        self.partitions: list[dict[str, object]] = []
        self.actions: list[tuple[float, dict | None]] = []
        self.ties = 0

    def add(self, pop: Population, tails: Tails) -> list[int] | None:
        n = len(pop.rows)
        targets = [pop.gold[i] == pop.gold[j] for i, j in design(n).pairs]
        p, q = tails
        self.truth.extend(targets)
        self.p.extend(p.tolist())
        self.q.extend(q.tolist())
        paired = np.where(targets, p, q)
        if not np.isfinite(paired).all() or np.any(paired <= 0):
            raise ValueError("numerical refusal")
        self.losses.append(float(-np.log(paired).mean()))
        self.briers.append(float(np.square(np.where(targets, q, p)).mean()))
        labels, risk = binder(tails, n)
        self.risks.append(risk)
        if labels is None:
            self.ties += 1
        else:
            self.partitions.append(partition(pop.gold, labels))
        self.actions.append((risk, None if labels is None else self.partitions[-1]))
        return labels

    def report(self) -> dict[str, object]:
        if len(self.losses) != 100:
            raise ValueError("incomplete exact panel")
        aggregate = scores(self.truth, self.p, self.q)
        if (
            not isinstance(aggregate["log_loss"], float)
            or abs(aggregate["log_loss"] - fmean(self.losses)) >= 1e-10
        ):
            raise ValueError("incompatible loss aggregation")
        metrics: defaultdict[str, list[float]] = defaultdict(list)
        for record in self.partitions:
            for name, value in record.items():
                if isinstance(value, tuple):
                    for key, v in zip(
                        ("precision", "recall", "f1"), value, strict=True
                    ):
                        if v is not None:
                            metrics[f"{name}_{key}"].append(float(v))
                elif isinstance(value, (int, float)):
                    metrics[name].append(float(value))
        return {
            "proper": aggregate,
            "binder": {
                "mean_posterior_risk": fmean(self.risks),
                "advisory_action_curve": action_curve(self.actions),
                "tied": self.ties,
                "unique": len(self.partitions),
                "conditional_on_defined": {
                    name: {"mean": fmean(values), "count": len(values)}
                    for name, values in metrics.items()
                },
            },
            "calibration_thresholds_met": aggregate["ece"] <= 0.03
            and aggregate["slope"] is not None
            and 0.9 <= aggregate["slope"] <= 1.1,
        }


def _panel(results: list[dict]) -> dict[str, object]:
    """Report each retrieval loss by field and scenario without record keys."""
    if len(results) != 100:
        raise ValueError("incomplete retrieval panel")
    return {
        "replicates": len(results),
        "n": results[0]["n"],
        "possible": sum(r["possible"] for r in results),
        "candidates": sum(r["candidates"] for r in results),
        "mean_recall": fmean(r["recall"] for r in results),
        "minimum_recall": min(r["recall"] for r in results),
        "mean_reduction": fmean(r["reduction"] for r in results),
        "misses": sum(r["misses"] for r in results),
        "fields": [
            {
                k: sum(r["fields"][j][k] for r in results)
                for k in ("hits", "misses", "exclusive")
            }
            for j in range(3)
        ],
        "below_98": sum(not r["passed"] for r in results),
    }


def _predictive(pop: Population, validation: Population) -> dict[str, float]:
    """Independent known-law replicate versus validation, preserving masks."""
    if pop.split != "train" or validation.split != "validation":
        raise ValueError("invalid predictive split")

    def distance(indices: tuple[int, ...]) -> float:
        def table(data: Population) -> Counter:
            return Counter(tuple(r.fields[j] for j in indices) for r in data.rows)

        a, b = table(pop), table(validation)
        return 0.5 * fsum(
            abs(a[k] / len(pop.rows) - b[k] / len(validation.rows))
            for k in a.keys() | b.keys()
        )

    return {"first_tv": distance((0,)), "joint_tv": distance((0, 1))}


def _manifest(scenario: int) -> dict[str, object]:
    return {
        "scenario": scenario,
        "protocol": "M1-v2",
        "seed": 20261227,
        "replicates": 100,
        "tracks": ["exact", "panel"],
        "splits": ["train", "validation", "test"],
        "engine": "CPython 3.13 Random",
        "stream": "unsigned SHA256 big-endian UTF-8 20261227/li-v2/{scenario}/{replicate}/{track}/{split}/{purpose}",
        "purposes": ["truth", "measure", "order", "audit"],
        "prior": "mep-v1 lambda=1 discount=0",
        "support": "misspecified_truncated" if scenario == 4 else "complete",
        "v1": "mask conditional",
        "v2": "joint masks",
        "publication": False,
    }


def run(scenario: int) -> dict[str, object]:
    """Compute one complete registered track pair with no adaptive retries."""
    manifest = _manifest(scenario)
    analyses: defaultdict[str, Summary] = defaultdict(Summary)
    panels = []
    shift = []
    sensitivity_deferrals = 0
    predictive: defaultdict[str, list[float]] = defaultdict(list)
    failures: Counter[str] = Counter()
    for rep in range(100):
        exact_train, exact_validation, test = (
            generate(scenario, rep, "exact", s) for s in ("train", "validation", "test")
        )
        training, validation, panel = (
            generate(scenario, rep, "panel", s) for s in ("train", "validation", "test")
        )
        for track, a, b in (
            ("exact", exact_train, exact_validation),
            ("panel", training, validation),
        ):
            for name, value in _predictive(a, b).items():
                predictive[f"{track}_{name}"].append(value)
        panels.append(synthetic(panel.rows, panel.gold))
        n = len(test.rows)
        try:
            v1 = baseline(test)
            analyses["v1"].add(test, v1)
            known = solve(projection(test), n)
            action = analyses["v2"].add(test, known)
            if scenario in (1, 5, 7, 8, 9, 13, 14, 15, 16) and not np.allclose(
                v1, known, rtol=0.0, atol=1e-10
            ):
                raise ValueError("control mismatch")
            if scenario in (2, 6):
                analyses["audited_v2"].add(test, solve(estimated(training, test), n))
            if scenario in (7, 11):
                old = generate(scenario, rep, "panel", "transfer_train")
                future = generate(scenario, rep, "exact", "transfer_test")
                analyses["transfer_known"].add(future, solve(projection(future), n))
                analyses["transfer_audited"].add(
                    future, solve(estimated(old, future), n)
                )
            if scenario == 10:
                stable = action is not None
                for setting in (0.02, 0.1):
                    alt = solve(projection(test, mnar=setting), n)
                    other = analyses[f"absence_{setting}"].add(test, alt)
                    shift.append(float(np.max(np.abs(alt[0] - known[0]))))
                    stable = stable and other == action
                sensitivity_deferrals += int(not stable)
        except (ValueError, ArithmeticError, RuntimeError) as error:
            # Do not log requests or per-record data. Keep every failure
            # and withhold the entire exact comparison on any refusal.
            failures[type(error).__name__] += 1
    manifest["panel"] = _panel(panels)
    manifest["train_validation_predictive"] = {
        k: fmean(v) for k, v in predictive.items()
    }
    manifest["failures"] = dict(failures)
    if scenario in (2, 7):
        manifest["M4"] = recovery()
    if failures:
        return manifest | {"status": "indeterminate"}
    manifest["exact"] = {name: summary.report() for name, summary in analyses.items()}
    first, second = analyses["v1"], analyses["v2"]
    loss = bootstrap(first.losses, second.losses)
    manifest["log_loss"] = loss
    manifest["brier"] = bootstrap(first.briers, second.briers)
    manifest["binder_posterior_risk"] = bootstrap(first.risks, second.risks)
    manifest["replicate_losses_v1_v2"] = list(
        zip(first.losses, second.losses, strict=True)
    )
    if scenario in (2, 6):
        gain = loss["relative_gain"]
        manifest["meets_10_percent"] = isinstance(gain, float) and gain >= 0.1
        manifest["audited_vs_v1"] = bootstrap(
            first.losses, analyses["audited_v2"].losses
        )
    if scenario in (7, 11):
        manifest["transfer"] = {
            "design": "source" if scenario == 7 else "future",
            "train": "panel/transfer_train",
            "test": "exact/transfer_test",
            "assumption": "common good noise, current reports",
            "known_vs_transfer": bootstrap(
                analyses["transfer_known"].losses, analyses["transfer_audited"].losses
            ),
        }
    if scenario == 10:
        manifest["sensitivity"] = {
            "max_abs_probability_shift": max(shift),
            "deferred_replicates": sensitivity_deferrals,
            "identified": False,
        }
    return manifest | {"status": "computed"}


def main() -> None:
    """Emit one aggregate JSON object on the registered worker runtime."""
    if sys.version_info[:2] != (3, 13) or sys.implementation.name != "cpython":
        raise RuntimeError("unregistered simulation runtime")
    if len(sys.argv) != 2 or sys.argv[1] not in {str(k) for k in range(1, 17)}:
        raise ValueError("expected scenario number from 1 through 16")
    print(json.dumps(run(int(sys.argv[1])), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
