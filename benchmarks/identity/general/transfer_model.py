"""Private K5 cut prediction. No observation label from the evaluation population."""

import threading
from dataclasses import dataclass, field

import numpy as np

from .continuous_rates import GRID, TOL, Audit
from .nested_model import Design
from .source_resolution import CELLS, PRIOR, check_equivalence, mixture
from .transfer_training import (
    Moments,
    Projection,
    conditional,
    learn,
    moments,
    positive_weights,
    weighted,
)

type Queries = list[tuple[int, int]]


def normalize(tails: np.ndarray, audit: Audit) -> np.ndarray:
    """Check both independently accumulated tails before and after division."""
    audit.positive("tails", tails, required=True)
    total = tails.sum(axis=1, keepdims=True)
    audit.verify("complement", total, 1.0)
    return audit.positive("tails_division", tails / total, required=True)


class Restricted:
    """Pair-only experiment. Keep the prior odds for the original roster."""

    def __init__(self, d: Design, queries: Queries):
        self.n = len(d.observed)
        if not 0 < len(queries) <= 130816 or any(
            not 0 <= i < j < self.n for i, j in queries
        ):
            raise ValueError("invalid scope")
        i, j = np.array(queries).T
        a, b = np.array(d.observed)[[i, j]]
        u, v = np.array(d.parent)[[a, b]]
        self.coarse = (u == v) / np.array(d.coarse)[u]
        self.fine = (a == b) / np.array(d.fine)[a]
        self.s, self.t = np.array(d.sources)[[i, j]]

    def _posterior(self, base, partial, exact):
        if not all(np.all(v > 0) for v in (base, partial, exact)):
            raise ArithmeticError("invalid coefficient")
        k = self.s, self.t
        ratio = base[k] + partial[k] * self.coarse + exact[k] * self.fine
        return np.column_stack((ratio / (self.n + ratio), self.n / (self.n + ratio)))

    def fixed(self, f):
        g = (1 + f) / 2
        a = (1 - f) / 2
        return self._posterior(
            a[:, None] + np.outer(g, a), np.outer(a, g) + np.outer(f, a), np.outer(f, f)
        )

    def integrated(self, stats: Moments):
        gg = (1 + stats.mean[:, None] + stats.mean + stats.second) / 4
        return self._posterior(1 - gg, gg - stats.second, stats.second)


@dataclass(repr=False)
class Study:
    d: Design
    queries: Queries
    audit: Audit = field(default_factory=Audit)
    charges: dict = field(
        default_factory=lambda: {"calls": 0, "work": 0, "bytes": 0, "dropped": [0] * 3}
    )

    def evaluate(self, point, preset=None):
        """One main-thread call, followed by a check under independent T elimination."""
        c = self.charges
        if c["calls"] >= 85 or threading.current_thread() != threading.main_thread():
            raise ValueError("dispatch refused")
        c["calls"] += 1
        if preset is None:
            result = self.d.solve_at(tuple(point.tolist()))
        else:
            result = self.d.solve(preset, inspect_rates=True)
        a = result.audit
        self.audit.verify("conditional", a["training"], conditional(self.d, point))
        c["work"] += a["work"]
        c["bytes"] = max(c["bytes"], a["bytes"])
        c["dropped"] = [x + y for x, y in zip(c["dropped"], a["dropped"], strict=True)]
        return np.column_stack(result.pairs(self.queries)), a

    def grid(self, r: Restricted):
        """Reproduce K3 with the original reduction order and its T-only log weights."""
        native = {}
        laws = []
        pairs = []
        for point, k in zip(GRID, CELLS, strict=True):
            values, a = self.evaluate(point, k)
            laws.append(values)
            pairs.append(r.fixed(point))
            native[k] = {
                j: a[j] for j in ("work", "bytes", "training", "prediction", "dropped")
            }
        t, u = (
            np.array([v[j] for v in native.values()])
            for j in ("training", "prediction")
        )
        check_equivalence(a["resolution"], t, u)
        cut = mixture(PRIOR, t, np.log(np.array(laws)))
        pair = mixture(PRIOR, t, np.log(np.array(pairs)))
        w, _ = positive_weights(cut.logs, self.audit)
        jensen(pair.tails, r.integrated(moments(GRID, w, self.audit)), self.audit)
        return cut.tails, pair.tails, native, cut.dropped, pair.dropped

    def predict(self, r: Restricted, projection: Projection):
        weights, _ = positive_weights(projection.logs, self.audit)
        full = np.zeros((len(self.queries), 2))
        pair = np.zeros_like(full)
        for point, w in zip(projection.points, weights, strict=True):
            values, _ = self.evaluate(point)
            full += weighted(w, values, self.audit)
            pair += weighted(w, r.fixed(point), self.audit)
        global_cut = normalize(full, self.audit)
        restricted_cut = normalize(pair, self.audit)
        jensen(restricted_cut, r.integrated(projection.stats), self.audit)
        return global_cut, restricted_cut


def jensen(pair, integrated, audit):
    normalize(integrated, audit)
    if (
        not max(
            (pair[:, 0] - integrated[:, 0]).max(), (integrated[:, 1] - pair[:, 1]).max()
        )
        < TOL
    ):
        raise ArithmeticError("pair concavity")


def discrepancy(x, y):
    return {
        "probability": float(abs(x - y).max()),
        "log_tails": abs(np.log(x) - np.log(y)).max(axis=0).tolist(),
    }


def estimate(d: Design, queries: Queries):
    """Freeze all eight estimates for one field before scoring any query."""
    d.shape()
    r = Restricted(d, queries)
    study = Study(d, queries)
    v = {}
    v["grid"], v["grid_pair"], native, a, b = study.grid(r)
    p, low, high = learn(d, study.audit)
    v["mean"], _ = study.evaluate(p.stats.mean)
    v["integrated"] = r.integrated(p.stats)
    v["coarse"], v["coarse_pair"] = study.predict(r, low)
    v["fine"], v["fine_pair"] = study.predict(r, high)
    for result in v.values():
        normalize(result, study.audit)
    counts = [len(x.points) for x in (low, high)]
    if not (
        1 <= counts[0] <= 16
        and counts[0] <= counts[1] <= 64
        and study.charges["calls"] == 5 + sum(counts)
    ):
        raise ValueError("invalid budget")
    report = {
        "native": native,
        "grid_dropped": [list(a), list(b)],
        "training": p.evidence,
        "moments": p.stats.aggregate(),
        "orders": list(map(len, p.axes)),
        "cells": counts,
        "residuals": [x.residual.tolist() for x in (low, high)],
        "global_change": discrepancy(v["coarse"], v["fine"]),
        "pair_change": discrepancy(v["coarse_pair"], v["fine_pair"]),
        "charges": study.charges,
        "errors": study.audit.errors,
        "underflow": study.audit.underflow,
    }
    return {k: tuple(x.T) for k, x in v.items()}, report
