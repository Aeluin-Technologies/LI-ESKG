"""Private U1 prior-predictive calibration. Release only replicated aggregates."""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from itertools import combinations
from random import Random
from time import perf_counter

import numpy as np

from . import evaluation
from .learning_design import (
    ABSENT,
    ERROR,
    GRID,
    WEIGHTS,
    predict,
    projection,
    request,
    review,
    row,
)
from .methods import solve
from .scale import limits, usage

REPLICATES = 1000
TRAINING = 12
SEED = 20261231
SCORES = ("parameter_brier", "parameter_log_loss", "pair_brier", "pair_log_loss")
LEARNERS = ("unlabelled", "noisy", "verified", "complete")
ARMS = ("prior", *LEARNERS, "oracle")
PAIRS = list(combinations(range(4), 2))
QUERIES = list(combinations(range(6), 2))


@dataclass(frozen=True, repr=False)
class Experiment:
    """Truth kept in the evaluator, separate from the training payload."""

    scenario: int
    training: list[dict]
    designs: dict[str, list[dict]]
    prediction: list[dict]
    gold: list[bool]


def _random(index: int, purpose: str) -> Random:
    key = f"{SEED}/U1/{index}/{purpose}".encode()
    return Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def _generate(rng: Random, t: int, n: int) -> tuple[list[dict], list[int]]:
    q, b = GRID[t]
    z = []
    states = {}
    rows = []
    for i in range(n):
        choice = rng.randrange(n + i)
        if choice < n:
            group = i
            x = rng.randrange(2)
            states[i] = (x, x if rng.random() < q else 1 - x)
        else:
            group = z[choice - n]
        z.append(group)
        bad = rng.random() < b
        source = i % 2
        fields = []
        for j, y in enumerate(states[group]):
            error = ERROR[source][j]
            if bad:
                error = (1 + error) / 2
            value = rng.randrange(2) if rng.random() < error else y
            fields.append(None if rng.random() < ABSENT[j] else value)
        rows.append(row(source, fields[0], fields[1]))
    return rows, z


def experiment(index: int) -> Experiment:
    """Draw one global scenario and generate independent complete populations."""
    if not 0 <= index < REPLICATES:
        raise ValueError("unregistered replicate")
    t = _random(index, "parameter").choices(range(4), weights=WEIGHTS, k=1)[0]
    train = _random(index, "training")
    audit = _random(index, "review")
    training = []
    designs = {k: [] for k in LEARNERS}
    for _ in range(TRAINING):
        rows, z = _generate(train, t, 4)
        training.extend(rows)
        i, j = audit.choice(PAIRS)
        linked = z[i] == z[j]
        answer = audit.random() < (0.85 if linked else 0.15)
        reports = {
            "unlabelled": [],
            "noisy": [review(i, j, answer, weak=True)],
            "verified": [review(i, j, linked)],
            "complete": [review(a, c, z[a] == z[c]) for a, c in PAIRS],
        }
        for name, answers in reports.items():
            designs[name].append({"size": 4, "reviews": answers})
    unseen, z = _generate(_random(index, "prediction"), t, 6)
    return Experiment(t, training, designs, unseen, [z[i] == z[j] for i, j in QUERIES])


def parameter(weights: np.ndarray, t: int) -> dict[str, float]:
    """Score scenario probabilities and the full boundary tie at 95 percent."""
    if (
        weights.shape != (4,)
        or not np.all((0 <= weights) & (weights <= 1))
        or abs(math.fsum(weights) - 1) >= 1e-10
        or not 0 <= t < 4
        or not weights[t] > 0
    ):
        raise ValueError("invalid training weights")
    ranked = sorted(weights, reverse=True)
    threshold = next(
        v for j, v in enumerate(ranked, 1) if math.fsum(ranked[:j]) >= 0.95
    )
    mask = weights >= threshold
    return {
        "true_mass": float(weights[t]),
        "brier": float(np.square(weights - np.eye(4)[t]).sum()),
        "log_loss": -math.log(weights[t]),
        "set_mass": math.fsum(weights[mask]),
        "included": float(mask[t]),
        "set_size": float(mask.sum()),
    }


def _trial(draw: Experiment):
    # A common predictive input, with no reviewed or labelled forecast pairs.
    data = request(draw.training, [], draw.prediction)
    control = {k: data[k] for k in ("selection", "queries", "budget")}
    control.update(method="exact", guides=[])
    for name in ARMS:
        if name in LEARNERS:
            out = predict(data | {"panels": draw.designs[name]})
            w = np.asarray(out["weights"])
            if not np.all(w > 0):
                raise ArithmeticError("lost scenario")
        else:
            model = projection(draw.prediction)
            w = np.asarray(WEIGHTS)
            if name == "oracle":
                w = np.eye(4)[draw.scenario]
                model["scenarios"] = [
                    model["scenarios"][draw.scenario] | {"weight": 1.0}
                ]
            out = solve(control | {"projection": model})
            if out["publishable"] or out["origin"] != "typed_research":
                raise ValueError("control authority")
        tails = np.array([out["probabilities"], out["complements"]])
        if (
            tails.shape != (2, len(QUERIES))
            or not np.all(tails > 0)
            or not np.all(np.abs(tails.sum(axis=0) - 1) < 1e-10)
        ):
            raise ArithmeticError("invalid predictions")
        yield name, parameter(w, draw.scenario), tails


def contrasts(values: dict[str, np.ndarray]) -> dict:
    """Paired differences against the same unlabelled fits, resampled by replicate."""
    base = values["unlabelled"]
    n = len(base)
    if not 2 <= n <= REPLICATES or any(
        v.shape != (n, len(SCORES)) or not np.isfinite(v).all() for v in values.values()
    ):
        raise ValueError("invalid bootstrap design")
    counts = np.random.default_rng(SEED).multinomial(
        n, np.full(n, 1 / n), size=evaluation.BOOT
    )
    result = {}
    for name, loss in values.items():
        if name == "unlabelled":
            continue
        change = loss - base
        bounds = np.quantile(counts @ change / n, [0.025, 0.975], axis=0)
        result[name] = {
            k: {
                "difference": float(change[:, j].mean()),
                "interval": bounds[:, j].tolist(),
            }
            for j, k in enumerate(SCORES)
        }
    return result


def run() -> dict:
    """Evaluate every replicate. Abort on any shortage or unavailable score."""
    y = np.empty((REPLICATES, len(QUERIES)), dtype=bool)
    scenarios = [0] * 4
    stats = {k: [] for k in ARMS}
    predictions = {k: np.empty((REPLICATES, 2, len(QUERIES))) for k in ARMS}
    for i in range(REPLICATES):
        draw = experiment(i)
        scenarios[draw.scenario] += 1
        y[i] = draw.gold
        for arm, metrics, tails in _trial(draw):
            stats[arm].append(metrics)
            predictions[arm][i] = tails
    values = {}
    results = {}
    for arm, table in stats.items():
        if len(table) != REPLICATES:
            raise ArithmeticError("missing trials")
        summary = {k: math.fsum(m[k] for m in table) / REPLICATES for k in table[0]}
        p, c = predictions[arm].transpose(1, 0, 2)
        pair = evaluation.scores(y.ravel(), p.ravel(), c.ravel())
        values[arm] = np.column_stack(
            (
                [x["brier"] for x in table],
                [x["log_loss"] for x in table],
                np.square(np.where(y, c, p)).mean(axis=1),
                -np.log(np.where(y, p, c)).mean(axis=1),
            )
        )
        for actual, expected in zip(
            values[arm].mean(axis=0),
            (summary["brier"], summary["log_loss"], pair["brier"], pair["log_loss"]),
            strict=True,
        ):
            if not abs(actual - expected) < 1e-10:
                raise ArithmeticError("unreconciled score")
        results[arm] = {"parameter": summary, "pairs": pair}
    return {
        "protocol": "U1",
        "replicates": REPLICATES,
        "seed": SEED,
        "grid_counts": scenarios,
        "training_rosters": TRAINING,
        "training_rows": 4 * TRAINING,
        "forecast_rows": 6,
        "resamples": evaluation.BOOT,
        "scores": results,
        "minus_unlabelled": contrasts(values),
        "eligible": False,
        "abstain": True,
        "publication": False,
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private U1 simulation failed", file=sys.stderr)
    start = perf_counter()
    report = run()
    report.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    print(json.dumps(report, allow_nan=False))
