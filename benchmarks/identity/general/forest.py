"""Private F1 experiment. Exact inference conditional on a finite latent order design."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .sources import Pair, Population, Row
from .splits import closed_groups

type Report = tuple[str | None, str | None]
type Roster = tuple[Report, ...]
type Tails = tuple[np.ndarray, np.ndarray]

SEED = 20261230
MAX_ROWS = 512
ORDERS = 100
DEPTHS = (0, 3, 12)


def orders(n: int) -> list[list[int]]:
    """Construct the common multiset without access to features or labels."""
    if not 2 <= n <= MAX_ROWS:
        raise ValueError("unbounded design")
    rng = random.Random(SEED)
    return [rng.sample(range(n), n) for _ in range(ORDERS)]


def project(records: tuple[Row, ...]) -> Roster:
    """Preserve empty and absent fields as distinct observations."""

    def value(x: str | None) -> str | None:
        if x is None:
            return None
        if not isinstance(x, str) or any(0xD800 <= ord(c) <= 0xDFFF for c in x[:12]):
            raise ValueError("invalid scalar projection")
        return x[:12]

    if not 2 <= len(records) <= MAX_ROWS or any(len(r.text) != 2 for r in records):
        raise ValueError("invalid roster")
    return tuple((value(r.text[0]), value(r.text[1])) for r in records)


class Base:
    """Position counts include stop only when the string ends before depth 12."""

    def __init__(self, values: list[str | None]):
        self.counts: list[Counter[str | None]] = [Counter() for _ in range(12)]
        for x in values:
            if x is not None:
                for j, c in enumerate(x):
                    self.counts[j][c] += 1
                if len(x) < 12:
                    self.counts[len(x)][None] += 1
        self.sizes = [c.total() + 1 for c in self.counts]

    def mass(self, x: str, depth: int) -> float:
        """Probability of the prefix cylinder, including any earlier stop."""
        return math.prod(
            (self.counts[j][x[j] if j < len(x) else None] + 1 / 1112065) / self.sizes[j]
            for j in range(min(depth, len(x) + 1))
        )


@dataclass(frozen=True, repr=False)
class Model:
    """Training-only hyperparameters shared between both observation laws."""

    base: tuple[Base, Base]
    strength: tuple[float, float]
    joint: np.ndarray
    complete: int

    @property
    def independent(self) -> np.ndarray:
        """Remove only dependence between the two depth draws."""
        return np.outer(self.joint.sum(axis=1), self.joint.sum(axis=0))


def fit(train: Population) -> Model:
    """Fit the predeclared agreement proxy. Require a closed training frame."""
    rows = project(train.records)
    closed_groups(train)
    counts = np.ones((3, 3))
    same = [1, 1]
    different = [1, 1]
    for i, j in train.pairs():
        linked = (i, j) in train.annotation
        levels = []
        for k in range(2):
            x, y = rows[i][k], rows[j][k]
            if x is None or y is None:
                continue
            if linked:
                levels.append(2 if x == y else int(x[:3] == y[:3]))
            elif x == y:
                same[k] += 1
            else:
                different[k] += 1
        if len(levels) == 2:
            counts[levels[0], levels[1]] += 1
    complete = int(counts.sum()) - counts.size
    if not complete:
        raise ValueError("no complete training links")
    return Model(
        (Base([r[0] for r in rows]), Base([r[1] for r in rows])),
        (different[0] / same[0], different[1] / same[1]),
        counts / counts.sum(),
        complete,
    )


def _ratios(model: Model, rows: Roster, k: int) -> tuple[float, np.ndarray]:
    """Build h over the ordered roster using strictly earlier counts.

    With agreement the child cylinder equals the parent's. For mismatching
    present reports the numerator vanishes, regardless of the parent mass.
    """
    values = [r[k] for r in rows]
    present = np.array([v is not None for v in values])
    either_missing = ~(present[:, None] & present[None, :])
    a = model.strength[k]
    size = a + (np.cumsum(present) - present)
    h = np.ones((len(rows), len(rows), 3))
    for j, d in enumerate(DEPTHS[1:], 1):
        ids: dict[str, int] = {}
        codes = np.array(
            [-1 if v is None else ids.setdefault(v[:d], len(ids)) for v in values]
        )
        earlier = np.tril(codes[:, None] == codes[None, :], -1)
        previous = earlier.sum(axis=1)
        b = np.array([1.0 if v is None else model.base[k].mass(v, d) for v in values])
        mass = (a * b + previous) / size
        if not np.all((mass[present] > 0) & (mass[present] <= 1)):
            raise ArithmeticError("invalid predictive mass")
        h[:, :, j] = np.where(either_missing, 1.0, earlier / mass[:, None])
    return math.fsum(map(math.log, mass[present])), h


def relative(model: Model, rows: Roster, pi: np.ndarray) -> tuple[float, np.ndarray]:
    """Return log root evidence and unnormalized earlier-parent likelihood ratios."""
    if (
        not 2 <= len(rows) <= MAX_ROWS
        or pi.shape != (3, 3)
        or not (np.all(pi >= 0) and pi[0, 0] > 0 and abs(float(pi.sum()) - 1) < 1e-12)
    ):
        raise ValueError("invalid copying law")
    first, x = _ratios(model, rows, 0)
    second, y = _ratios(model, rows, 1)
    w = np.tril(((x @ pi) * y).sum(axis=2), -1)
    if not np.isfinite(w).all() or np.count_nonzero(w > 0) != math.comb(len(w), 2):
        raise ArithmeticError("missing parent mass")
    return first + second, w


def posterior_weights(logs: list[float]) -> np.ndarray:
    """Normalize on the relative scale. Refuse even a single lost order."""
    if not len(logs) or not np.isfinite(logs).all():
        raise ArithmeticError("invalid evidence")
    with np.errstate(all="raise"):
        weights = np.exp(np.asarray(logs) - logsumexp(logs))
    if not np.all(weights > 0) or abs(math.fsum(weights) - 1) >= 1e-10:
        raise ArithmeticError("invalid order mass")
    return weights


def _check(p: np.ndarray, c: np.ndarray) -> None:
    if not (np.all(p > 0) and np.all(c > 0) and np.all(abs(p + c - 1) < 1e-10)):
        raise ArithmeticError("inconsistent tails")


def _conditional(w: np.ndarray, order: list[int], queries: np.ndarray) -> Tails:
    """Both tails without subtraction, then undo the permutation."""
    n = len(order)
    p = np.eye(n)
    c = np.zeros_like(p)
    for i in range(1, n):
        previous = w[i, :i]
        denom = n + previous.sum()
        p[i, :i] = p[:i, i] = (previous @ p[:i, :i]) / denom
        c[i, :i] = c[:i, i] = (n + previous @ c[:i, :i]) / denom
    triangle = np.tril_indices(n, -1)
    _check(p[triangle], c[triangle])
    a, b = np.argsort(order)[queries]
    return p[a, b], c[a, b]


def solve(
    model: Model,
    rows: Roster,
    design: list[list[int]],
    queries: list[Pair],
    pi: np.ndarray,
) -> tuple[Tails, dict]:
    """Stream orders twice, never retaining an order-by-pair sample."""
    n = len(rows)
    if (
        not 2 <= n <= MAX_ROWS
        or not 1 <= len(design) <= ORDERS
        or not 1 <= len(queries) <= math.comb(n, 2)
        or any(
            len(order) != n
            or any(type(i) is not int for i in order)
            or sorted(order) != list(range(n))
            for order in design
        )
        or any(
            type(i) is not int or type(j) is not int or not 0 <= i < j < n
            for i, j in queries
        )
        or len(set(queries)) != len(queries)
        or any(
            len(row) != 2
            or any(
                x is not None
                and (
                    not isinstance(x, str)
                    or len(x) > 12
                    or any(0xD800 <= ord(s) <= 0xDFFF for s in x)
                )
                for x in row
            )
            for row in rows
        )
    ):
        raise ValueError("invalid finite experiment")

    with np.errstate(all="raise"):
        reference = []
        logs = []
        for order in design:
            log_b, w = relative(model, tuple(rows[i] for i in order), pi)
            reference.append(log_b)
            logs.append(math.fsum(np.log((n + w.sum(axis=1)) / (n + np.arange(n)))))
            del w
        if not np.isfinite(reference).all() or np.ptp(reference) >= 1e-10:
            raise ArithmeticError("inconsistent reference")
        weights = posterior_weights(logs)
        indices = np.asarray(queries).T
        total = np.zeros((2, len(queries)))
        low, high = np.ones(len(queries)), np.zeros(len(queries))
        for order, weight in zip(design, weights, strict=True):
            _, w = relative(model, tuple(rows[i] for i in order), pi)
            p, c = _conditional(w, order, indices)
            del w
            term = weight * np.stack((p, c))
            if not np.all(term > 0):
                raise ArithmeticError("lost conditional tail")
            total += term
            low = np.minimum(low, p)
            high = np.maximum(high, p)
        _check(*total)

    spread = high - low
    return (total[0], total[1]), {
        "orders": len(design),
        "log_evidence": float(reference[0] + (logsumexp(logs) - math.log(len(logs)))),
        "reference_spread": float(np.ptp(reference)),
        "max_weight": float(weights.max()),
        "effective_orders": 1 / math.fsum(float(w) ** 2 for w in weights),
        "max_range": float(spread.max()),
        "mean_range": float(spread.mean()),
        "over_tenth": int(np.count_nonzero(spread > 0.1)),
    }
