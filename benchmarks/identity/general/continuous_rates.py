"""K4 continuous and four-point priors for two verified same-source pair tables."""

import json
import math
import sys
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.special import betaln, roots_jacobi

Q = np.array([1.0, 3.0, 2.0, 2.0]) / 8
PARENT = np.array([0, 0, 1, 1])
BACKGROUND = np.outer(Q, Q)
COARSE = 2 * np.equal.outer(PARENT, PARENT)
FINE = np.diag(1 / Q)
HYPER = ((1.5, 2.5), (2.5, 1.5))
POINTS = (0.25, 0.35, 0.5, 0.65, 0.75)
PAIRS = ((0, 0), (0, 1), (1, 1))
GRID = np.array([[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]])
TOL = 1e-10


@dataclass
class Audit:
    """Absolute discrepancies and instrumentation of discarded positive terms."""

    errors: dict[str, float] = field(default_factory=dict)
    underflow: dict[str, int] = field(default_factory=dict)

    def verify(self, name, actual, expected):
        err = float(np.max(np.abs(actual - expected)))
        if not err < TOL:
            raise ArithmeticError(name)
        self.errors[name] = max(err, self.errors.get(name, 0.0))

    def positive(self, name, values, *, required=False):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ArithmeticError(name)
        lost = int(np.count_nonzero(values == 0))
        self.underflow[name] = self.underflow.get(name, 0) + lost
        if lost and required:
            raise ArithmeticError(name)
        return values

    def normalize(self, logs, name):
        if not np.isfinite(logs).all():
            raise ArithmeticError(name)
        peak = logs.max(axis=-1, keepdims=True)
        weights = self.positive(name, np.exp(logs - peak))
        total = weights.sum(axis=-1, keepdims=True)
        normalized = weights / total
        # Division can erase a subnormal that survived exponentiation.
        lost = int(np.count_nonzero((weights > 0) & (normalized == 0)))
        key = name + "_division"
        self.underflow[key] = self.underflow.get(key, 0) + lost
        return normalized, (peak + np.log(total))[..., 0]


def check_cutoff(values):
    if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ArithmeticError("invalid CDF")
    if any((abs(values - x) <= TOL).any() for x in (0.025, 0.975)):
        raise ArithmeticError("ambiguous tail")


def admit(counts, oracle):
    """Check table shape, integer entries and equal totals before any fit."""
    if (
        type(counts) is not np.ndarray
        or counts.ndim != 4
        or counts.shape[1:] != (2, 4, 4)
        or not 1 <= len(counts) <= 1000
        or counts.dtype.kind not in "ui"
        or counts.max() > 512
        or counts.min() < 0
    ):
        raise ValueError("pair tables")
    flat = counts.reshape(len(counts), 2, 16).astype(np.int64)
    totals = flat.sum(axis=-1)
    m = int(totals[0, 0])
    if not np.all(totals == m) or not (1 <= m <= 512 or (oracle and m == 0)):
        raise ValueError("pair totals")
    return flat, m


def joint(left, right, product):
    """Joint report masses. Inputs are first moments and a joint moment."""
    g = (1 + left + right + product) / 4
    return BACKGROUND * (
        1
        + np.asarray(g)[..., None, None] * (COARSE - 1)
        + np.asarray(product)[..., None, None] * (FINE - COARSE)
    )


def likelihood(counts, nodes):
    matrix = joint(nodes, nodes, nodes**2)
    if not (matrix > 0).all():
        raise ArithmeticError("pair mass")
    return counts @ np.log(matrix).reshape(len(nodes), 16).T


@dataclass(frozen=True)
class Conditional:
    evidence: np.ndarray
    mean: np.ndarray
    second: np.ndarray
    variance: np.ndarray


@dataclass(frozen=True)
class Fit:
    evidence: np.ndarray
    mean: np.ndarray
    second: np.ndarray
    cross: np.ndarray
    sd: np.ndarray
    weights: np.ndarray
    states: tuple[Conditional, ...]

    def predict(self, s, t):
        product = self.second[:, s] if s == t else self.cross
        return joint(self.mean[:, s], self.mean[:, t], product)


@lru_cache(maxsize=64)
def rule(n, a, b):
    if not 1 <= n <= 576 or a not in (1.5, 2.5) or b not in (1.0, 1.5, 2.5):
        raise ValueError("integration rule")
    x, w = roots_jacobi(n, b - 1, a - 1)
    u = (x + 1) * 0.5
    if not ((u > 0) & (u < 1) & (w > 0) & np.isfinite(w)).all():
        raise ArithmeticError("invalid nodes")
    return u, np.log(w / w.sum())


def discrete(counts, audit):
    ll = likelihood(counts, np.array([0.25, 0.75]))
    logs = np.stack(
        [ll[:, 0, i] + ll[:, 1, j] for i in range(2) for j in range(2)], axis=1
    )
    weights, evidence = audit.normalize(
        logs + np.log(np.array([5, 3, 3, 5]) / 16), "grid_cells"
    )
    low = weights @ (GRID == 0.25)
    high = weights @ (GRID == 0.75)
    for endpoint in (low, high):
        audit.positive("grid_endpoints", endpoint, required=True)
    audit.verify("grid_sum", low + high, 1)
    return Fit(
        evidence,
        weights @ GRID,
        weights @ (GRID**2),
        weights @ GRID.prod(axis=1),
        0.5 * np.sqrt(low) * np.sqrt(high),
        np.stack([low, high], axis=-1),
        (),
    )


def continuous(counts, n, audit):
    states = []
    for a, b in HYPER:
        nodes, logw = rule(n, a, b)
        w, evidence = audit.normalize(likelihood(counts, nodes) + logw, "full_nodes")
        mean = w @ nodes
        variance = (w * (nodes - mean[..., None]) ** 2).sum(axis=-1)
        states.append(Conditional(evidence, mean, w @ (nodes**2), variance))
    scores = np.column_stack([p.evidence.sum(axis=1) for p in states])
    weights, evidence = audit.normalize(scores - math.log(2), "hyperstates")
    audit.positive("hyperweights", weights, required=True)

    def mix(values):
        return sum(w[:, None] * v for w, v in zip(weights.T, values, strict=True))

    mean = mix([p.mean for p in states])
    second = mix([p.second for p in states])
    cross = sum(w * p.mean.prod(axis=1) for w, p in zip(weights.T, states, strict=True))
    var = mix([p.variance + (p.mean - mean) ** 2 for p in states])
    audit.verify("variance", var + mean**2, second)
    return Fit(evidence, mean, second, cross, np.sqrt(var), weights, tuple(states))


def compare(audit, key, x, y):
    for attr in ("evidence", "mean", "second", "cross", "sd", "weights"):
        audit.verify(key + "_" + attr, getattr(x, attr), getattr(y, attr))
    for p, r in zip(x.states, y.states, strict=True):
        for attr in ("evidence", "mean", "second", "variance"):
            audit.verify(key + "_state_" + attr, getattr(p, attr), getattr(r, attr))


def fit(counts, audit, *, oracle=False):
    """Both predictions use counts alone. Keep scoring thresholds out of fitting."""
    data, m = admit(counts, oracle)
    grid = discrete(data, audit)
    fitted = continuous(data, m + 2, audit)
    compare(audit, "full", fitted, continuous(data, m + 32, audit))
    for model in (grid, fitted):
        if not (
            (model.mean > 0)
            & (model.mean < 1)
            & (model.second < model.mean)
            & (model.sd > 0)
            & np.isfinite(model.sd)
        ).all():
            raise ArithmeticError("moments")
        for pair in PAIRS:
            j = model.predict(*pair)
            audit.positive("prediction", j, required=True)
            audit.verify("joint", j.sum(axis=(-2, -1)), 1)
            for axis in (-1, -2):
                audit.verify("margins", j.sum(axis=axis), Q)
    return grid, fitted


def split(counts, n, threshold, fitted, audit):
    """Lower and upper tail integrals directly, each conditional on both rates' shared state."""
    by_state = []
    for (a, b), state in zip(HYPER, fitted.states, strict=True):
        tails = []
        for upper in (False, True):
            alpha, beta = (b, a) if upper else (a, b)
            u, logw = rule(n, alpha, 1.0)
            terms = []
            for s, t in enumerate(threshold):
                scale = 1 - t if upper else t
                x = scale * u
                base = alpha * math.log(scale) - math.log(alpha) - betaln(alpha, beta)
                logmass = logw + base + (beta - 1) * np.log1p(-x)
                _, z = audit.normalize(
                    likelihood(counts[:, s], 1 - x if upper else x) + logmass,
                    "split_nodes",
                )
                terms.append(z - state.evidence[:, s])
            tails.append(np.column_stack(terms))
        probabilities = audit.positive(
            "conditional_tails", np.exp(np.stack(tails, axis=-1)), required=True
        )
        audit.verify("tail_sum", probabilities.sum(axis=-1), 1)
        by_state.append(probabilities)
    result = sum(
        w[:, None, None] * p for w, p in zip(fitted.weights.T, by_state, strict=True)
    )
    audit.positive("tails", result, required=True)
    audit.verify("mixed_sum", result.sum(axis=-1), 1)
    return np.stack(by_state, axis=1), result


def tails(counts, threshold, fitted, audit, *, oracle=False):
    data, m = admit(counts, oracle)
    if (
        len(threshold) != 2
        or not all(t in POINTS for t in threshold)
        or len(fitted.states) != 2
    ):
        raise ValueError("tail thresholds")
    first, p = split(data, m + 32, threshold, fitted, audit)
    second, q = split(data, m + 64, threshold, fitted, audit)
    audit.verify("split", first, second)
    audit.verify("mixed_split", p, q)
    if not oracle:
        check_cutoff(p)
        check_cutoff(q)
        if not np.array_equal(p >= 0.025, q >= 0.025):
            raise ArithmeticError("tail decision")
    return second, q


def output(build):
    sys.excepthook = lambda kind, *_: print(
        "K4 refused", kind.__name__, file=sys.stderr
    )
    warnings.simplefilter("error")
    record = json.dumps(
        build()
        | {"protocol": "K4", "abstain": True, "eligible": False, "publication": False},
        allow_nan=False,
    )
    if len(record.encode()) + 1 > 262144:
        raise ValueError("aggregate size")
    print(record)
