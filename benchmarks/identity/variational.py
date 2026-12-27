"""Finite variational support for the unchanged M-EP stick process.

This is a research comparator. It cannot authorize or emit a partition.
Only the assignment family is truncated. The final stick is random.
"""

import json
import math
import sys
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from latent import Field, Study, studies
from population_metrics import canonical
from scipy.special import betaln, digamma, logsumexp, softmax
from stability import F, I, report


@dataclass(frozen=True)
class Column:
    """Distinct observed categories, with identical residual logits folded together."""

    cardinality: int
    unused: int
    index: I
    contrast: F
    offset: F

    @staticmethod
    def from_field(field: Field, sources: list[int]) -> "Column":
        n = len(sources)
        levels = field.levels
        keys = sorted({x for x in field.values if x is not None})
        if (
            len(field.values) != n
            or not 2 <= levels <= 4096
            or any(x < 0 or x >= levels for x in keys)
        ):
            raise ValueError("alphabet")
        if (
            not field.redraw_ppm
            or any(not 1000 <= x <= 999000 for x in field.redraw_ppm)
            or any(not 0 <= s < len(field.redraw_ppm) for s in sources)
        ):
            raise ValueError("sources")
        mapping = {x: j for j, x in enumerate(keys)}
        ix = np.array(
            [mapping[x] if x is not None else 0 for x in field.values], dtype=np.int64
        )
        noise = np.array([field.redraw_ppm[s] / 1e6 for s in sources])
        valid = np.array([x is not None for x in field.values])
        return Column(
            levels,
            levels - max(len(keys), 1),
            ix,
            np.where(valid, np.log1p(levels * (1 - noise) / noise), 0.0),
            np.where(valid, np.log(noise / levels), 0.0),
        )

    def statistic(self, ids: I, r: F) -> F:
        out = np.zeros((self.cardinality - self.unused, r.shape[1]))
        np.add.at(out, self.index[ids], r * self.contrast[ids, None])
        return out

    def predict(self, t: F, ids: I) -> tuple[F, float]:
        """Expected log emissions and KL of latent attributes to their uniform prior."""
        high = t.max(axis=0)
        z = high + np.log(np.exp(t - high).sum(axis=0) + self.unused * np.exp(-high))
        phi = np.exp(t - z)
        kl = float(np.sum((t * phi).sum(axis=0) - z + math.log(self.cardinality)))
        return self.offset[ids, None] + self.contrast[ids, None] * phi[
            self.index[ids]
        ], kl


@dataclass(frozen=True)
class VariationalFit:
    p: F
    q: F
    bound: list[float]
    remainder: float
    prior_remainder: float
    occupancy: float
    changes: list[float]


def solve(case: Study, k: int, stochastic: bool) -> VariationalFit:
    """Coordinate ascent or damped minibatch updates of global natural parameters."""
    n = len(case.sources)
    if not 2 <= n <= 512 or not n <= k <= 2 * n or not 1 <= len(case.fields) <= 4:
        raise ValueError("study budget")
    if case.prior.lambda_ppm is None or case.prior.discount_ppm is None:
        raise ValueError("M-EP only")
    theta = n * case.prior.lambda_ppm / 1e6
    d = case.prior.discount_ppm / 1e6
    if not theta > 0 or not 0 <= d < 1:
        raise ValueError("M-EP parameters")
    prior_a = 1.0 - d
    prior_b = theta + np.arange(1, k + 1) * d
    cols = [Column.from_field(f, case.sources) for f in case.fields]
    rng = np.random.default_rng(814181)
    all_rows = np.arange(n, dtype=np.int64)
    # Nearly separate labels break the symmetry without using gold links.
    r = np.full((n, k), 0.01 / k)
    r[all_rows, rng.permutation(n)] += 0.99
    counts = r.sum(axis=0)
    stats = [col.statistic(all_rows, r) for col in cols]

    def local(ids: I) -> tuple[F, float, float]:
        a = prior_a + counts
        b = prior_b + np.cumsum(counts[::-1])[::-1] - counts
        elog = digamma(a) - digamma(a + b)
        skip = digamma(b) - digamma(a + b)
        kl = float(
            np.sum(
                betaln(prior_a, prior_b)
                - betaln(a, b)
                + (a - prior_a) * elog
                + (b - prior_b) * skip
            )
        )
        logits = np.tile(elog + np.r_[0.0, np.cumsum(skip[:-1])], (len(ids), 1))
        for col, t in zip(cols, stats, strict=True):
            terms, cost = col.predict(t, ids)
            logits += terms
            kl += cost
        # The optimal local categorical log normalizer includes its entropy.
        elbo = float(logsumexp(logits, axis=1).sum() - kl)
        return softmax(logits, axis=1), elbo, float(np.prod(b / (a + b)))

    r, bound, rest = local(all_rows)
    curve = [bound]
    changes = []
    batch = math.ceil(n / 4) if stochastic else n
    for step in range(1, 129 if stochastic else 33):
        if stochastic:
            ids = rng.choice(n, batch, replace=False)
            weight = (step + 4) ** (-0.65)
            sub, _, _ = local(ids)
        else:
            ids = all_rows
            weight = 1.0
            sub = r
        scale = weight * n / batch
        counts = (1 - weight) * counts + scale * sub.sum(axis=0)
        stats = [
            (1 - weight) * t + scale * col.statistic(ids, sub)
            for col, t in zip(cols, stats, strict=True)
        ]
        if not stochastic or step % 4 == 0:
            previous = r
            r, bound, rest = local(all_rows)
            curve.append(bound)
            changes.append(float(np.abs(previous - r).max()))
    if not np.isfinite(curve).all() or (not stochastic and min(np.diff(curve)) < -1e-7):
        raise ValueError("ELBO")
    np.testing.assert_allclose(r.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    # Preserve the tail even when dominant responsibilities round to one.
    other = 1 - r
    removed = r.copy()
    idx = r.argmax(axis=1)
    removed[all_rows, idx] = 0.0
    other[all_rows, idx] = removed.sum(axis=1)
    triu = np.triu_indices(n, 1)
    p = (r @ r.T)[triu]
    q = (r @ other.T)[triu]
    total = p + q
    if not np.all((p > 0) & (q > 0)):
        raise ValueError("finite variational tails")
    occupancy = float((1.0 - np.prod(other, axis=0)).sum())
    return VariationalFit(
        p / total,
        q / total,
        curve,
        rest,
        float(np.prod(prior_b / (prior_b + prior_a))),
        occupancy,
        changes,
    )


def compare(case: Study) -> None:
    n = len(case.sources)
    truth = np.array(canonical(case.truth), dtype=np.int64)
    i, j = np.triu_indices(n, 1)
    y = truth[i] == truth[j]
    reference = None
    for k in (n, 2 * n):
        for stochastic in (False, True):
            start = perf_counter()
            fit = solve(case, k, stochastic)
            duration = perf_counter() - start
            if reference is None:
                reference = fit.p
            delta = np.abs(reference - fit.p)
            result = {
                "pin": case.pin(),
                "panel": case.panel,
                "kernel": "svi" if stochastic else "vi",
                "n": n,
                "sticks": k,
                "budget_epochs": 32,
                "seed": 814181,
                "elbo": fit.bound,
                "change": fit.changes,
                "prior_remainder": fit.prior_remainder,
                "posterior_remainder": fit.remainder,
                "mean_entities": fit.occupancy,
                "seconds": duration,
                "vs_vi_n_mean": float(delta.mean()),
                "vs_vi_n_max": float(delta.max()),
                "metrics": report(fit.p, y, truth, case.base, complement=fit.q),
                "abstain": True,
            }
            print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    compare(studies(sys.argv[1]))
