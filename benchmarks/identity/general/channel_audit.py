"""Controlled M4 source branch audits, independent of grouped fitting.

These are fixed-design trials with *observed branch labels* in a verified
good regime. Observed disagreements cannot substitute for branch labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite
from random import Random
from statistics import fmean, median, stdev
from typing import TypedDict

from scipy.special import betaincinv, betaln


@dataclass(frozen=True)
class Posterior:
    """Positive Beta posterior shapes."""

    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def interval(self) -> tuple[float, float]:
        """Equal-tailed interval conditional on the specified hypermean."""
        lo, hi = (float(betaincinv(self.alpha, self.beta, p)) for p in (0.025, 0.975))
        if not 0 < lo < hi < 1:
            raise ValueError("unrepresentable interval")
        return lo, hi


@dataclass(frozen=True)
class Hierarchy:
    """Finite group posterior and conditionally independent source laws."""

    weights: tuple[float, ...]
    components: tuple[tuple[Posterior, ...], ...]

    def means(self) -> tuple[float, ...]:
        """Integrate over the common hyperparameter."""
        return tuple(
            fsum(w * p.mean for w, p in zip(self.weights, params, strict=True))
            for params in zip(*self.components, strict=True)
        )

    def joint_draw(self, rng: Random) -> tuple[float, ...]:
        """Draw one hypermean for the entire source population."""
        parameters = rng.choices(self.components, self.weights, k=1)[0]
        return tuple(rng.betavariate(p.alpha, p.beta) for p in parameters)


def pool(
    counts: tuple[tuple[int, int], ...],
    grid: tuple[float, ...],
    concentration: float = 4.0,
) -> Hierarchy:
    """Update an equally weighted finite grid with disjoint audit counts."""
    if (
        not 1 <= len(counts) <= 16
        or not 1 <= len(grid) <= 64
        or not 0.01 <= concentration <= 10000
    ):
        raise ValueError("audit bounds")
    if len(set(grid)) != len(grid) or any(not 1e-6 <= m <= 1 - 1e-6 for m in grid):
        raise ValueError("invalid group means")
    if any(
        type(n) is not int or type(k) is not int or not 0 <= k <= n <= 1_000_000
        for k, n in counts
    ):
        raise ValueError("invalid branch trial counts")
    log_weights = []
    components = []
    for m in grid:
        a, b = concentration * m, concentration * (1 - m)
        laws = tuple(Posterior(a + k, b + n - k) for k, n in counts)
        log_weights.append(
            fsum(float(betaln(p.alpha, p.beta) - betaln(a, b)) for p in laws)
        )
        components.append(laws)
    peak = max(log_weights)
    weights = tuple(exp(w - peak) for w in log_weights)
    total = fsum(weights)
    if not all(isfinite(x) and x > 0 and x / total > 0 for x in weights):
        raise ValueError("unrepresentable audit weights")
    return Hierarchy(tuple(x / total for x in weights), tuple(components))


class Contrast(TypedDict):
    truth: float
    mean: float
    coverage: float
    standardized_bias: float | None
    interval_width: float
    valid_coverage: bool


def contrast(truth: float, laws: list[Posterior]) -> Contrast:
    """Evaluate the M4 contrast with across-replicate sample variability."""
    if len(laws) != 100:
        raise ValueError("incomplete audit")
    intervals = [p.interval() for p in laws]
    means = [p.mean for p in laws]
    mean = fmean(means)
    sd = stdev(means)
    covered = sum(lo <= truth <= hi for lo, hi in intervals)
    return {
        "truth": truth,
        "mean": mean,
        "coverage": covered / 100,
        "standardized_bias": abs(mean - truth) / sd if sd else None,
        "interval_width": fmean(hi - lo for lo, hi in intervals),
        "valid_coverage": 90 <= covered <= 98,
    }


class Recovery(TypedDict):
    replicates: int
    contrasts: dict[str, Contrast]
    median_standardized_bias: float | None
    passed: bool
    predictive: dict[str, float]
    sensitivity: dict[str, object]


def summary(
    contrasts: dict[str, Contrast],
    predictive: dict[str, float],
    sensitivity: dict[str, object],
) -> Recovery:
    """Coverage and bias are necessary checks, not scientific promotion."""
    biases = [v["standardized_bias"] for v in contrasts.values()]
    complete = [b for b in biases if b is not None]
    middle = median(complete) if len(complete) == len(contrasts) == 3 else None
    return {
        "replicates": 100,
        "contrasts": contrasts,
        "median_standardized_bias": middle,
        "passed": middle is not None
        and middle < 0.15
        and all(c["valid_coverage"] for c in contrasts.values()),
        "predictive": predictive,
        "sensitivity": sensitivity,
    }
