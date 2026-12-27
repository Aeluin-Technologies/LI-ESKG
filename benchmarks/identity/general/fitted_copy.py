"""Private F3 grid. A fixed dictionary and separate labelled and unlabelled rosters."""

import json
import math
from dataclasses import dataclass
from itertools import combinations, product

import licorne
import numpy as np

from . import forest
from . import token_copy as tc
from .sources import Pair

STRENGTH = {"half": 0.5, "unit": 1.0, "three_halves": 1.5, "double": 2.0}
GRID = tuple(product(STRENGTH, (0.25, 1.0, 4.0, 16.0)))
ARMS = {
    "fixed": [i for i, x in enumerate(GRID) if x == ("unit", 1.0)],
    "distortion": [i for i, (_, lamb) in enumerate(GRID) if lamb == 1.0],
    "cardinality": [i for i, (tag, _) in enumerate(GRID) if tag == "unit"],
    "joint": list(range(len(GRID))),
}
TINY = float(np.finfo(float).tiny)


def channel(data: dict, tag: str) -> tuple[np.ndarray, float, dict]:
    """Accept only the closed private origin with matching grid tag and exact charges."""
    t, n = len(data["training"]), len(data["rows"])
    if not (2 <= t <= 512 and 2 <= n <= 512 and tag in STRENGTH) or "strength" in data:
        raise ValueError("unapproved channel")
    raw = licorne.general_token_strength_v1(
        json.dumps(data | {"strength": tag}, allow_nan=False)
    )
    if len(raw.encode()) > 8 * 1024 * 1024:
        raise ValueError("oversized channel")
    out = json.loads(raw)
    present = [None not in row for row in data["training"]]
    groups = data["groups"]
    design = data["design"]
    counts = [0, 0]
    for i, j in combinations(range(t), 2):
        if (
            present[i]
            and present[j]
            and (design == "All" or design["Cross"][i] != design["Cross"][j])
        ):
            counts[groups[i] == groups[j]] += 1
    s = t + n
    expected = {
        "work": 16384 * s * s + 65536 * s + 65536,
        "bytes": 16384 * s + 16 * n * (n - 1) + 1048576,
        "linked": counts[1],
        "unlinked": counts[0],
    }
    if (
        out["origin"] != "private_token_strength_v1"
        or out["strength"] != tag
        or out["abstain"] is not True
        or out["publishable"] is not False
        or any(
            type(out[k]) is not int or out[k] != v or v < 1 for k, v in expected.items()
        )
        or set(out)
        != set(expected)
        | {"origin", "strength", "abstain", "publishable", "ratios", "log_root"}
        or len(out["ratios"]) != n * (n - 1)
        or type(out["log_root"]) is not float
        or not math.isfinite(out["log_root"])
        or out["log_root"] > 0
    ):
        raise ValueError("private frame mismatch")
    ratios = np.asarray(out["ratios"])
    if (
        ratios.shape != (n * (n - 1),)
        or ratios.dtype != np.float64
        or not np.isfinite(ratios).all()
        or np.any(ratios < TINY)
    ):
        raise ValueError("invalid private ratios")
    matrix = np.zeros((n, n))
    matrix[~np.eye(n, dtype=bool)] = ratios
    return matrix, out["log_root"], expected


@dataclass
class Loss:
    """Track omissions in bounded summaries independently of finite log likelihoods."""

    weights: int = 0
    products: int = 0

    def weighted(self, w: float, x: np.ndarray) -> np.ndarray:
        """Count products below the normal range, including those flushed to zero."""
        with np.errstate(under="ignore"):
            out = w * x
        if w > 0 and w < 1 and np.any(out < TINY):
            mask = (x > 0) & (out < TINY)
            self.products += int(np.count_nonzero(mask))
            out[mask] = 0.0
        return out

    def report(self) -> dict:
        return {
            "omitted_weights": self.weights,
            "omitted_products": self.products,
            "omitted_mass_bound": self.weights * math.exp(-700) + self.products * TINY,
        }


def normalize(logs: np.ndarray, audit: Loss) -> tuple[np.ndarray, float]:
    """Return scaled weights and log mean. Never discard an original log likelihood."""
    if logs.ndim != 1 or not 1 <= len(logs) <= 1600 or not np.isfinite(logs).all():
        raise ArithmeticError("invalid log likelihood")
    peak = float(logs.max())
    delta = logs - peak
    keep = delta >= -700
    audit.weights += len(logs) - int(np.count_nonzero(keep))
    x = np.exp(delta, where=keep, out=np.zeros_like(logs, dtype=float))
    s = math.fsum(x)
    weights = x / s
    if not abs(math.fsum(weights) - 1) < 1e-10:
        raise ArithmeticError("weight normalization")
    return weights, peak + math.log(s / len(x))


def _tails(tails: np.ndarray) -> None:
    forest._check(*tails)
    if np.any(tails < TINY):
        raise ArithmeticError("lost representable tail")


@dataclass(frozen=True, repr=False)
class Cell:
    """Log means relative to each root law and the two prediction tails."""

    train: float
    predict: float
    orders: np.ndarray
    tails: np.ndarray


def labelled(w: np.ndarray, order: list[int], labels: np.ndarray, lamb: float) -> float:
    """Sum over compatible parents. Each block has exactly one initial root."""
    n = len(order)
    z = labels[order]
    earlier = tc.ordered(w, order)
    linked = earlier.sum(axis=1, where=z[:, None] == z[None, :])
    theta = n * lamb
    return math.fsum(
        np.log(np.where(linked > 0, linked, theta) / (theta + np.arange(n)))
    )


def _cell(
    t: np.ndarray,
    u: np.ndarray,
    labels: np.ndarray,
    td: list,
    ud: list,
    idx: np.ndarray,
    lamb: float,
    audit: Loss,
) -> Cell:
    _, train = normalize(np.array([labelled(t, o, labels, lamb) for o in td]), audit)
    theta = len(u) * lamb
    divisor = theta + np.arange(len(u))
    logs = np.array(
        [
            math.fsum(np.log((theta + tc.ordered(u, o).sum(axis=1)) / divisor))
            for o in ud
        ]
    )
    weights, predict = normalize(logs, audit)
    total = np.zeros((2, idx.shape[1]))
    for o, w in zip(ud, weights, strict=True):
        tails = np.stack(forest._conditional(tc.ordered(u, o) / lamb, o, idx))
        _tails(tails)
        total += audit.weighted(float(w), tails)
    _tails(total)
    return Cell(train, predict, weights, total)


@dataclass(frozen=True, repr=False)
class Posterior:
    """Private contributions for one arm. Only aggregates can leave the worker."""

    fit: np.ndarray
    posterior: np.ndarray
    tails: np.ndarray
    variance: np.ndarray
    summary: dict


def _moments(ids: list[int], weights: np.ndarray) -> dict:
    result = {
        "max_weight": float(weights.max()),
        "effective_cells": 1 / math.fsum(float(w) ** 2 for w in weights),
    }
    for k, x in (
        ("gamma", [STRENGTH[GRID[i][0]] for i in ids]),
        ("lambda", [GRID[i][1] for i in ids]),
    ):
        mean = math.fsum(float(w) * v for w, v in zip(weights, x, strict=True))
        result[k] = mean
        result[k + "_sd"] = math.sqrt(
            math.fsum(
                float(w) * (v - mean) ** 2 for w, v in zip(weights, x, strict=True)
            )
        )
    return result


def _arm(
    cells: list[Cell], ids: list[int], roots: tuple[float, float], audit: Loss
) -> Posterior:
    train = np.array([cells[i].train for i in ids])
    fit, logt = normalize(train, audit)
    weights, logtu = normalize(train + np.array([cells[i].predict for i in ids]), audit)
    lt = roots[0] + logt
    lu = roots[1] + (logtu - logt)
    if not all(math.isfinite(x) and x < 1e-10 for x in (lt, lu)):
        raise ArithmeticError("invalid evidence")
    tails = np.zeros_like(cells[0].tails)
    joint = []
    for i, w in zip(ids, weights, strict=True):
        tails += audit.weighted(float(w), cells[i].tails)
        joint.extend(audit.weighted(float(w), cells[i].orders))
    _tails(tails)
    if not abs(math.fsum(joint) - 1) < 1e-10:
        raise ArithmeticError("invalid joint mass")
    variance = np.zeros_like(tails[0])
    for i, w in zip(ids, weights, strict=True):
        variance += audit.weighted(float(w), (cells[i].tails[0] - tails[0]) ** 2)
    if not np.all((variance >= 0) & (variance <= 0.25 + 1e-10)):
        raise ArithmeticError("invalid variance")
    summary = {
        "training": _moments(ids, fit),
        "prediction": _moments(ids, weights),
        "log_labelled": lt,
        "log_evidence": lu,
        "max_joint_weight": float(max(joint)),
        "effective_joint": 1 / math.fsum(float(w) ** 2 for w in joint),
        "max_variance": float(variance.max()),
        "mean_variance": float(variance.mean()),
        "variance_over_cent": int(np.count_nonzero(variance > 0.01)),
    }
    return Posterior(fit, weights, tails, variance, summary)


@dataclass(frozen=True, repr=False)
class Study:
    """Hold only reduced cells and aggregate results, no order-by-query cube."""

    cells: list[Cell]
    arms: dict[str, Posterior]
    audit: dict


def _design(n: int, orders: list[list[int]]) -> None:
    if (
        not 2 <= n <= 512
        or not 1 <= len(orders) <= 100
        or any(
            len(o) != n
            or any(type(i) is not int for i in o)
            or sorted(o) != list(range(n))
            for o in orders
        )
    ):
        raise ValueError("invalid order design")


def compute(
    training: dict,
    labels: list[int],
    prediction: dict,
    queries: list[Pair],
    td: list[list[int]],
    ud: list[list[int]],
) -> Study:
    """No prediction labels. Integrate the two finite order supports independently."""
    t, n = len(training["rows"]), len(prediction["rows"])
    _design(t, td)
    _design(n, ud)
    if (
        len(labels) != t
        or not 1 <= len(queries) <= math.comb(n, 2)
        or any(
            type(i) is not int or type(j) is not int or not 0 <= i < j < n
            for i, j in queries
        )
        or len(set(queries)) != len(queries)
        or any(training[k] != prediction[k] for k in ("training", "groups", "design"))
    ):
        raise ValueError("invalid grid frame")
    next_group = 0
    for i in labels:
        if type(i) is not int or not 0 <= i <= next_group:
            raise ValueError("noncanonical labels")
        next_group += int(i == next_group)
    cells = []
    audit = Loss()
    idx = np.asarray(queries).T
    z = np.asarray(labels)
    reference = None
    with np.errstate(all="raise"):
        for tag in STRENGTH:
            a, rt, ct = channel(training, tag)
            b, ru, cu = channel(prediction, tag)
            if reference is not None and reference != (rt, ru, ct, cu):
                raise ValueError("changed root law")
            reference = (rt, ru, ct, cu)
            for key, lamb in GRID:
                if key == tag:
                    cells.append(_cell(a, b, z, td, ud, idx, lamb, audit))
            del a, b
        arms = {name: _arm(cells, ids, (rt, ru), audit) for name, ids in ARMS.items()}
        g = arms["distortion"].fit
        l = arms["cardinality"].fit
        both = arms["joint"].fit.reshape(len(g), len(l))
        with np.errstate(under="ignore"):
            error = float(
                max(
                    abs(both - np.outer(g, l)).max(),
                    abs(both.sum(axis=1) - g).max(),
                    abs(both.sum(axis=0) - l).max(),
                )
            )
        if not error < 1e-10:
            raise ArithmeticError("nonseparable labelled update")
    return Study(
        cells,
        arms,
        {
            "separation_error": error,
            "training_charge": ct,
            "prediction_charge": cu,
            **audit.report(),
        },
    )
