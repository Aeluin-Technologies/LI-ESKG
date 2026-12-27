"""H1 reference for noisy binary reports with known training groups."""

from __future__ import annotations

import json
import sys
from enum import Enum
from itertools import product
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from .scale import limits, usage

type Matrix = NDArray[np.float64]
type Design = list[tuple[int, int]]

N = 2048
REPS = 1000
KEEP = 8192
TRUTH = np.array([0.8, 0.7, 0.6, 0.7, 0.45])
ALIAS = np.array([0.75, 0.56 / 0.75, 0.6, 0.7, (0.802 - 0.75**2) / (1 - 0.75**2)])
NAMES = (
    "source_0_error",
    "source_1_error",
    "source_2_error",
    "latent_equality",
    "shared_error",
)
SIGNS = np.array(list(product((-1, 1), repeat=4)), dtype=float).T


class Study(Enum):
    """Fixed root and cap for each independent recovery experiment."""

    H1 = (20261230, 1)
    H2 = (20261231, 16)


def stream(
    replicate: int, purpose: int, study: Study = Study.H1
) -> np.random.Generator:
    """Assign one independent stream per collection and purpose."""
    if not 0 <= replicate < REPS or not 0 <= purpose < 8:
        raise ValueError("invalid study stream")
    return np.random.default_rng(
        np.random.SeedSequence([study.value[0], replicate, purpose])
    )


def _check(theta: Matrix) -> None:
    if (
        theta.ndim != 2
        or theta.shape[1] != 5
        or not 1 <= len(theta) <= 2 * KEEP
        or not ((theta > 0) & (theta < 1)).all()
    ):
        raise ValueError("invalid parameter design")


def agreement(theta: Matrix) -> Matrix:
    """Equality probabilities for the five disjoint training collections."""
    _check(theta[None, :])
    a, b, c, rho, eta = theta
    return (
        1
        + np.array(
            [a * b, a * c, b * c, rho * a * b, rho * (a * a + eta * (1 - a * a))]
        )
    ) / 2


def inverse(p: Matrix) -> Matrix:
    """Restrict draws in observable coordinates to the physical interior."""
    if (
        p.ndim != 2
        or p.shape[1] != 5
        or not 1 <= len(p) <= 2 * KEEP
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("invalid observable moments")
    x, y, z, d, e = (2 * p[(p > 0.5).all(axis=1)] - 1).T
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.sqrt(x * y / z)
        rho = d / x
        theta = np.column_stack([a, x / a, y / a, rho, (e / rho - a * a) / (1 - a * a)])
    return theta[((theta > 0) & (theta < 1)).all(axis=1)]


def fit(counts: Design, rng: np.random.Generator) -> tuple[Matrix | None, int]:
    """Replay the original single-block H1 experiment."""
    samples, first, _ = batch(counts, rng, Study.H1)
    return samples, first


def batch(
    counts: Design, rng: np.random.Generator, study: Study
) -> tuple[Matrix | None, int, int]:
    """Accept in stream order up to the prespecified proposal cap."""
    if not isinstance(study, Study):
        raise TypeError("unregistered budget")
    if len(counts) != 5 or any(
        type(n) is not int or type(k) is not int or n != N or not 0 <= k <= n
        for n, k in counts
    ):
        raise ValueError("invalid training counts")
    hits = np.array([k for _, k in counts])
    retained = np.empty((KEEP, 5))
    used = first = 0
    limit = study.value[1]
    for block in range(1, limit + 1):
        valid = inverse(rng.beta(1 + hits, 1 + N - hits, size=(2 * KEEP, 5)))
        if block == 1:
            first = len(valid)
        take = min(KEEP - used, len(valid))
        retained[used : used + take] = valid[:take]
        used += take
        del valid
        if used == KEEP:
            return retained, first, block
    return None, first, limit


def table(theta: Matrix) -> Matrix:
    """Normalized complete report probabilities, ordered by four signs."""
    _check(theta)
    a, b, _, rho, eta = theta.T
    shared = a * a + eta * (1 - a * a)
    other = b * b + eta * (1 - b * b)
    x, y, z, w = SIGNS
    moments = np.column_stack(
        [rho * shared, rho * other, a * b, rho * a * b, shared * other]
    )
    terms = np.stack([x * y, z * w, x * z + y * w, x * w + y * z, x * y * z * w])
    cells = (1 + moments @ terms) / 16
    if not (cells > 0).all() or not (np.abs(cells.sum(axis=1) - 1) < 1e-10).all():
        raise ValueError("unsupported cell mass")
    return cells


def marginals(cells: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """Four one-field probabilities and the two within-source joint laws."""
    joint = cells.reshape(4, 4)
    return (SIGNS > 0) @ cells, joint.sum(axis=1), joint.sum(axis=0)


def assign(cells: Matrix, pair: tuple[int, int, int, int]) -> Matrix:
    """Integrate both entity factors together under one parameter draw."""
    if (
        cells.ndim != 2
        or cells.shape[1] != 16
        or not 1 <= len(cells) <= KEEP
        or any(not 0 <= x < 4 for x in pair)
    ):
        raise ValueError("assignment shape")
    a, b, c, d = pair
    mass = np.array(
        [
            (cells[:, 4 * a + l] * cells[:, 4 * b + r]).mean()
            for l, r in ((c, d), (d, c))
        ]
    )
    if not np.isfinite(mass).all() or not (mass > 0).all():
        raise ValueError("assignment support")
    tails = mass / mass.sum()
    if not (tails > 0).all() or not abs(tails.sum() - 1) < 1e-10:
        raise ValueError("assignment precision")
    return tails


def _reports(rng: np.random.Generator, n: int, l: int, r: int) -> NDArray[np.int64]:
    def sign(mean: float) -> NDArray[np.int64]:
        return np.where(rng.random(n) < (1 + mean) / 2, 1, -1)

    u = sign(0.0)
    v = u * sign(TRUTH[3])

    def source(s: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        e = sign(TRUTH[s])
        g = sign(TRUTH[s])
        f = np.where(rng.random(n) < TRUTH[4], e, g)
        return u * e, v * f

    return np.column_stack((*source(l), *source(r)))


def training(rep: int, study: Study) -> Design:
    """Keep only agreements of observed fields on distinct groups."""
    result = []
    for j, (l, r, x, y) in enumerate(
        ((0, 1, 0, 2), (0, 2, 0, 2), (1, 2, 0, 2), (0, 1, 0, 3), (0, 1, 0, 1))
    ):
        records = _reports(stream(rep, j, study), N, l, r)
        result.append((N, int(np.count_nonzero(records[:, x] == records[:, y]))))
    return result


def _parameters(draws: Matrix) -> Matrix:
    return np.column_stack([(1 - draws[:, :3]) / 2, (1 + draws[:, 3]) / 2, draws[:, 4]])


def _summary(values: Matrix) -> Matrix:
    return np.vstack(
        [
            values.mean(axis=0),
            np.quantile(values, [0.025, 0.975], axis=0, method="linear"),
        ]
    )


def _validation(rep: int, study: Study) -> Matrix:
    rows = _reports(stream(rep, 6, study), N, 0, 1)
    index = (rows > 0) @ np.array([8, 4, 2, 1])
    return np.bincount(index, minlength=16) / N


def _distance(before: Matrix, after: Matrix) -> list[float]:
    x, l, r = marginals(before)
    y, s, t = marginals(after)
    return [
        float(np.abs(x - y).mean()),
        *(float(np.abs(a - b).sum() / 2) for a, b in ((l, s), (r, t), (before, after))),
    ]


def _permutation(rep: int, study: Study, alternatives: tuple[Matrix, ...]) -> Matrix:
    rng = stream(rep, 7, study)
    rows = _reports(rng, 2, 0, 1)
    left, right = ((rows > 0).reshape(2, 2, 2) @ np.array([2, 1])).T
    reverse = int(rng.integers(2))
    query = (int(left[0]), int(left[1]), int(right[reverse]), int(right[1 - reverse]))
    forecasts = np.stack([assign(cells, query) for cells in alternatives])
    return np.column_stack(
        [forecasts[:, 1 - reverse] ** 2, -np.log(forecasts[:, reverse])]
    )


def evaluate(study: Study) -> dict:
    """Report all replicates or withhold the batch on insufficient support."""
    truth = _parameters(TRUTH[None, :])[0]
    known = table(TRUTH[None, :])
    summaries, discrepancies, distances, scores, counts = [], [], [], [], []
    blocks = []
    for rep in range(REPS):
        draws, count, used = batch(training(rep, study), stream(rep, 5, study), study)
        blocks.append(used)
        counts.append(count)
        if draws is None:
            continue
        physical = _parameters(draws)
        summaries.append(_summary(physical))
        first, second = np.split(physical, 2)
        discrepancies.append(np.abs(_summary(first) - _summary(second)))
        cells = table(draws)
        prediction = cells.mean(axis=0)
        distances.append(
            [
                _distance(prediction, known[0]),
                _distance(prediction, _validation(rep, study)),
            ]
        )
        scores.append(
            _permutation(
                rep, study, (cells, table(draws.mean(axis=0, keepdims=True)), known)
            )
        )

    result = {
        "protocol": study.name,
        "replicates": REPS,
        "entities_per_collection": N,
        "retained": KEEP,
        "shortages": REPS - len(summaries),
        "status": "indeterminate",
        "abstain": True,
        "publication": False,
        "eligible": False,
        "without_source_2": "nonidentifiable",
    }
    if study is Study.H1:
        result.update(
            proposed=2 * KEEP,
            minimum_accepted=min(counts),
            mean_accepted=float(np.mean(counts)),
        )
    else:
        result.update(
            first_block_shortages=sum(n < KEEP for n in counts),
            first_block_minimum=min(counts),
            first_block_mean=float(np.mean(counts)),
            total_blocks=sum(blocks),
            maximum_blocks=max(blocks),
            block_limit=study.value[1],
            block_size=2 * KEEP,
        )
    if len(summaries) != REPS:
        return result
    means, lo, hi = np.stack(summaries, axis=1)
    sd = means.std(axis=0, ddof=1)
    if not np.isfinite(sd).all() or not (sd > 0).all():
        return result
    bias = np.abs(means.mean(axis=0) - truth) / sd
    coverage = ((lo <= truth) & (truth <= hi)).mean(axis=0)
    stability = np.max(discrepancies, axis=0)
    result["parameters"] = {
        key: {
            "truth": float(truth[i]),
            "mean": float(means[:, i].mean()),
            "sd": float(sd[i]),
            "standardized_bias": float(bias[i]),
            "coverage": float(coverage[i]),
            "width": float((hi[:, i] - lo[:, i]).mean()),
            "max_half_difference_mean_lo_hi": stability[:, i].tolist(),
        }
        for i, key in enumerate(NAMES)
    }
    result["median_bias"] = float(np.median(bias))
    result["predictive_discrepancy"] = {
        key: dict(
            zip(
                ("mean_single", "joint_0", "joint_1", "complete"),
                row.tolist(),
                strict=True,
            )
        )
        for key, row in zip(
            ("truth", "validation"), np.mean(distances, axis=0), strict=True
        )
    }
    result["permutation"] = {
        key: {"brier": float(row[0]), "log_loss": float(row[1])}
        for key, row in zip(
            ("integrated", "plugin", "known"), np.mean(scores, axis=0), strict=True
        )
    }
    passed = ((coverage >= 0.90) & (coverage <= 0.98)).all() and np.median(bias) < 0.15
    result["status"] = "local_pass" if passed else "failed"
    return result


if __name__ == "__main__":
    sys.excepthook = lambda *_: print("private recovery worker failed", file=sys.stderr)
    start = perf_counter()
    study = Study[sys.argv[1]] if len(sys.argv) == 2 else Study.H1
    report = evaluate(study)
    report.update(worker=limits(), usage=usage(), seconds=perf_counter() - start)
    print(json.dumps(report, allow_nan=False))
