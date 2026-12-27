"""K5. Learn the shared two-rate distribution from verified group membership."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logsumexp

from .continuous_rates import TOL, Audit, rule
from .nested_model import Design

type Pair = tuple[float, float]


def _ratio(d: Design, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Integrate one latent key per group using positive increments to the redraw mass."""
    shape = np.broadcast_shapes(u.shape, v.shape)
    if math.prod(shape) > 266**2:
        raise ValueError("unbounded rule")
    rates = (u, v)
    redraw = tuple(np.log1p(-f) - math.log(2.0) for f in rates)
    blocks = defaultdict(list)
    for k, h, s in zip(d.labels, d.training, d.train_sources, strict=True):
        blocks[k].append((h, s))
    result = np.zeros(shape)
    for group in blocks.values():
        if len(group) == 1:
            continue
        parents = defaultdict(Counter)
        base = np.zeros(shape)
        for h, s in group:
            base += redraw[s]
            parents[d.parent[h]][h, s] += 1
        mass = np.zeros(shape)
        for j, counts in parents.items():
            coarse = d.coarse[j]
            inc = counts.total() * math.log1p(1 / coarse)
            parent = math.log(coarse) + inc
            mass = np.logaddexp(mass, parent + math.log(-math.expm1(-inc)))
            extra = defaultdict(float)
            for (h, s), number in counts.items():
                odds = rates[s] / (1 - rates[s])
                gain = np.log1p(odds * (2 * coarse / (coarse + 1) / d.fine[h]))
                extra[h] = extra[h] + number * gain
            for h, z in extra.items():
                mass = np.logaddexp(
                    mass, math.log(d.fine[h]) + inc + z + np.log(-np.expm1(-z))
                )
        result += base + mass
    if not np.isfinite(result).all():
        raise ArithmeticError("invalid training law")
    return result


def conditional(d: Design, point: Pair) -> float:
    """Training log ratio at an interior node, excluding all U evidence."""
    return float(_ratio(d, np.asarray(point[0]), np.asarray(point[1])))


def positive_weights(logs: np.ndarray, audit: Audit) -> tuple[np.ndarray, float]:
    w, z = audit.normalize(logs.ravel(), "weights")
    audit.verify("total", w.sum(), 1.0)
    return w.reshape(logs.shape), float(z)


def weighted(w: np.ndarray, x: np.ndarray, audit: Audit) -> np.ndarray:
    value = w * x
    count = int(np.count_nonzero((value == 0) & (w > 0) & (x != 0)))
    audit.underflow["products"] = audit.underflow.get("products", 0) + count
    return value


@dataclass(frozen=True, repr=False)
class Moments:
    mean: np.ndarray
    second: np.ndarray
    covariance: np.ndarray
    redraw: np.ndarray
    partial: np.ndarray

    def aggregate(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "second": self.second.tolist(),
            "covariance": self.covariance.tolist(),
            "sd": np.sqrt(np.diag(self.covariance)).tolist(),
        }


def moments(x: np.ndarray, w: np.ndarray, audit: Audit) -> Moments:
    mean = weighted(w[:, None], x, audit).sum(axis=0)
    z = x - mean

    def products(v):
        return weighted(w[:, None, None], v[:, :, None] * v[:, None, :], audit).sum(
            axis=0
        )

    raw, cov = products(x), products(z)
    audit.verify("covariance", cov + np.outer(mean, mean), raw)
    if not np.all((mean >= 1e-8) & (mean <= 1 - 1e-8)):
        raise ArithmeticError("invalid centroid")
    # Compute both rare coefficients from positive terms at each node.
    # The moment identity is a check, never the numerical estimate.
    g = (1 + x) / 2
    a = (1 - x) / 2

    def average(values):
        return weighted(w[:, None, None], values, audit).sum(axis=0)

    redraw = average(a[:, :, None] + g[:, :, None] * a[:, None, :])
    partial = average(a[:, :, None] * g[:, None, :] + x[:, :, None] * a[:, None, :])
    gg = (1 + mean[:, None] + mean + raw) / 4
    audit.verify("redraw", redraw, 1 - gg)
    audit.verify("partial", partial, gg - raw)
    return Moments(mean, raw, cov, redraw, partial)


@dataclass(frozen=True, repr=False)
class Posterior:
    axes: tuple[np.ndarray, np.ndarray]
    logs: np.ndarray
    stats: Moments
    evidence: float


def integrate(d: Design, extra: int, audit: Audit) -> Posterior:
    """Tensor Jacobi rule under the common symmetric beta base."""
    d.shape()
    if extra not in (0, 8):
        raise ValueError("quadrature order")

    def axis(s):
        n = max(8, 2 * ((d.train_sources.count(s) + 7) // 4)) + extra
        if n > 266:
            raise ValueError("oversized rule")
        return rule(n, 1.5, 1.5)

    u, a = axis(0)
    v, b = axis(1)
    logs = np.log(2 * (u[:, None] * v + (1 - u[:, None]) * (1 - v))) + a[:, None] + b
    audit.verify("prior", logsumexp(logs), 0.0)
    logs += _ratio(d, u[:, None], v)
    w, z = positive_weights(logs, audit)
    points = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
    return Posterior((u, v), logs - z, moments(points, w.ravel(), audit), z)


@dataclass(frozen=True, repr=False)
class Projection:
    points: np.ndarray
    logs: np.ndarray
    stats: Moments
    residual: np.ndarray


def _partition(
    axis: np.ndarray, logs: np.ndarray, depth: int, audit: Audit
) -> list[slice]:
    groups = [slice(0, len(axis))]
    for _ in range(depth):
        out = []
        for g in groups:
            if g.stop == g.start + 1:
                out.append(g)
                continue
            w, _ = positive_weights(logs[g], audit)
            pivot = weighted(w, axis[g], audit).sum()
            # Every atom has finite log mass, so the exact pivot is strictly
            # interior. Keep the end atom separate if rounding obscures this.
            j = int(np.searchsorted(axis, pivot, side="right"))
            j = min(g.stop - 1, max(g.start + 1, j))
            out.extend([slice(g.start, j), slice(j, g.stop)])
        groups = out
    return groups


def psd(matrix: np.ndarray) -> None:
    if not np.linalg.eigvalsh(matrix).min() >= -TOL:
        raise ArithmeticError("invalid residual")


def compress(p: Posterior, depth: int, active: set[int], audit: Audit) -> Projection:
    """Replace each joint rectangle with its mass and two-dimensional barycenter."""
    if depth not in (2, 3) or not active or not active <= {0, 1}:
        raise ValueError("invalid compression")
    groups = [
        _partition(x, logsumexp(p.logs, axis=1 - s), depth if s in active else 0, audit)
        for s, x in enumerate(p.axes)
    ]
    logs = []
    points = []
    covariances = []
    for i, j in product(*groups):
        w, z = positive_weights(p.logs[i, j], audit)
        pair = np.stack(np.meshgrid(p.axes[0][i], p.axes[1][j], indexing="ij"), axis=-1)
        local = moments(pair.reshape(-1, 2), w.ravel(), audit)
        logs.append(z)
        points.append(local.mean)
        covariances.append(local.covariance)
    x = np.array(points)
    w, z = positive_weights(np.array(logs), audit)
    audit.verify("cell_mass", z, 0.0)
    stats = moments(x, w, audit)
    residual = weighted(w[:, None, None], np.array(covariances), audit).sum(axis=0)
    psd(residual)
    audit.verify("mean", stats.mean, p.stats.mean)
    audit.verify("total_covariance", stats.covariance + residual, p.stats.covariance)
    return Projection(x, np.array(logs) - z, stats, residual)


def learn(d: Design, audit: Audit) -> tuple[Posterior, Projection, Projection]:
    """Fit from T. Only the set of prediction sources affects compression."""
    p = integrate(d, 0, audit)
    other = integrate(d, 8, audit)
    audit.verify("training", p.evidence, other.evidence)
    for field in ("mean", "second", "covariance", "redraw", "partial"):
        audit.verify(field, getattr(p.stats, field), getattr(other.stats, field))
    coarse, fine = (compress(p, k, set(d.sources), audit) for k in (2, 3))
    psd(coarse.residual - fine.residual)
    if not np.trace(fine.residual) <= np.trace(coarse.residual) + TOL:
        raise ArithmeticError("refinement")
    return p, coarse, fine
