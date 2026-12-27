"""K5 small-support reference independent of the nested elimination."""

import json
import math
import sys
import warnings
from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.special import logsumexp

from .continuous_rates import GRID, HYPER, PARENT, Audit, Q, fit, rule
from .key_oracle import blocks, worlds
from .nested_model import Design
from .nested_oracle import cases
from .source_resolution import CELLS, PRIOR
from .transfer_model import Restricted, estimate
from .transfer_training import learn


def direct(d, points, audit):
    """Explicit emission matrices, one independent anonymous key per leftover mass."""
    support = list(d.fine)
    groups = list(d.parent)
    for j, mass in enumerate(d.coarse):
        extra = mass - math.fsum(
            x for x, k in zip(d.fine, d.parent, strict=True) if k == j
        )
        if extra > 0:
            support.append(extra)
            groups.append(j)
    extra = 1 - math.fsum(d.coarse)
    if extra > 0:
        support.append(extra)
        groups.append(len(d.coarse))
    q = np.asarray(support)
    audit.verify("background", q.sum(), 1.0)
    parent = np.equal.outer(groups, groups)
    within = parent * q / (parent @ q)[:, None]
    copy = np.eye(len(q))
    rates = points[:, :, None, None]
    channel = rates * copy + (1 - rates) * (within + q) / 2
    audit.verify("emission", channel.sum(axis=-1), 1.0)
    audit.verify("stationary", q @ channel, q)

    def score(keys, sources):
        logs = np.log(channel) - np.log(q)
        y = np.array([logs[:, s, :, h] for h, s in zip(keys, sources, strict=True)])

        def block(indices):
            return logsumexp(np.log(q) + y[list(indices)].sum(axis=0), axis=-1)

        return block

    t = score(d.training, d.train_sources)
    return sum(t(b) for b in blocks(d.labels)), score(d.observed, d.sources)


def reflected(d, p, queries, audit):
    """Integrate the joint T law conditionally on each shared beta state."""
    rates = []
    logs = []
    ratios = []
    for a, b in HYPER:
        x, w = rule(13, a, b)
        grid = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1).reshape(-1, 2)
        score, emission = direct(d, grid, audit)
        rates.append(grid)
        logs.append(score + np.add.outer(w, w).ravel() - math.log(2.0))
        ratios.append(np.stack([emission(pair) for pair in queries]))
    x = np.concatenate(rates)
    data = np.concatenate(logs)
    z = logsumexp(data)
    weights = np.exp(data - z)
    mean = weights @ x
    second = (x.T * weights) @ x
    audit.verify("training", p.evidence, z)
    audit.verify("means", p.stats.mean, mean)
    audit.verify("second", p.stats.second, second)
    audit.verify("covariance", p.stats.covariance, second - np.outer(mean, mean))
    log_r = logsumexp(np.concatenate(ratios, axis=1) + data, axis=1) - z
    return pair_tails(log_r, len(d.observed))


def pair_tails(log_r, n):
    a = math.log(n)
    return (
        np.stack((log_r, np.full_like(log_r, a)), axis=-1)
        - np.logaddexp(log_r, a)[..., None]
    )


def enumerate_roster(d, points, queries, audit):
    n = len(d.observed)
    training, emit = direct(d, points, audit)
    terms = []
    events = []
    prior = []
    memo = {}
    for z in worlds(n):
        cluster = blocks(z)
        probability = (
            n ** len(cluster)
            * math.prod(math.factorial(len(b) - 1) for b in cluster)
            / math.prod(range(n, 2 * n))
        )
        prior.append(probability)
        for b in cluster:
            if b not in memo:
                memo[b] = emit(b)
        terms.append(math.log(probability) + sum(memo[b] for b in cluster))
        events.append([z[i] == z[j] for i, j in queries])
    audit.verify("prior", math.fsum(prior), 1.0)
    values = np.asarray(terms)
    normal = logsumexp(values, axis=0)
    audit.verify("posterior", np.exp(values - normal).sum(axis=0), 1.0)
    tails = np.stack(
        [
            [logsumexp(values[event], axis=0) - normal for event in (same, ~same)]
            for same in np.array(events).T
        ]
    ).transpose(2, 0, 1)
    pairs = pair_tails(np.stack([emit(pair) for pair in queries], axis=1), n)
    return training, normal, tails, pairs, len(prior)


def check(name, a, b, audit):
    audit.verify(name + "_log", a, b)
    audit.verify(name, np.exp(a), np.exp(b))


def reverse(d):
    fine, parent, labels = {}, {}, {}
    training = [fine.setdefault(i, len(fine)) for i in reversed(d.training)]
    observed = [fine.setdefault(i, len(fine)) for i in reversed(d.observed)]
    return Design(
        training,
        [labels.setdefault(k, len(labels)) for k in reversed(d.labels)],
        d.train_sources[::-1],
        observed,
        d.sources[::-1],
        [parent.setdefault(d.parent[i], len(parent)) for i in fine],
        [d.fine[i] for i in fine],
        [d.coarse[j] for j in parent],
    )


def compare(d, audit):
    n = len(d.observed)
    queries = list(combinations(range(n), 2))
    p, low, high = learn(d, audit)
    integrated = reflected(d, p, queries, audit)
    boundary = [[1e-8, 1 - 1e-8], [1 - 1e-8, 1e-8], [1e-8] * 2, [1 - 1e-8] * 2]
    points = np.vstack([GRID, p.stats.mean, low.points, high.points, boundary])
    t, u, full, pairs, total = enumerate_roster(d, points, queries, audit)
    r = Restricted(d, queries)
    for j, point in enumerate(points):
        answer = d.solve_at(tuple(point.tolist()))
        audit.verify("fixed_T", answer.audit["training"], t[j])
        audit.verify("fixed_U", answer.audit["prediction"], u[j])
        check("fixed", np.log(np.column_stack(answer.pairs(queries))), full[j], audit)
        check("pair", np.log(r.fixed(point)), pairs[j], audit)
        if j < 4:
            old = d.solve(CELLS[j])
            check("legacy", np.log(np.column_stack(old.pairs(queries))), full[j], audit)
    if len(d.fine) == 1:
        try:
            d.solve(CELLS[0], inspect_rates=True)
        except ValueError:
            return total, len(points)
        raise ArithmeticError("unexpected resolution")
    values, report = estimate(d, queries)
    actual = {k: np.log(np.column_stack(v)) for k, v in values.items()}
    check("integrated", actual["integrated"], integrated, audit)
    check("mean", actual["mean"], full[4], audit)
    for label, offset, logs in (
        ("grid", 0, t[:4] + np.log(PRIOR)),
        ("coarse", 5, low.logs),
        ("fine", 5 + len(low.points), high.logs),
    ):
        for suffix, law in (("", full), ("_pair", pairs)):
            weights = logs - logsumexp(logs)
            expected = logsumexp(
                law[offset : offset + len(logs)] + weights[:, None, None], axis=0
            )
            check("cut", actual[label + suffix], expected, audit)
    swap = replace(
        d,
        sources=[1 - i for i in d.sources],
        train_sources=[1 - i for i in d.train_sources],
    )
    for name, other, order in (
        ("swap", swap, queries),
        ("permute", reverse(d), [(n - 1 - j, n - 1 - i) for i, j in queries]),
    ):
        estimates, meta = estimate(other, order)
        audit.verify(name + "_T", report["training"], meta["training"])
        for k, x in estimates.items():
            check(name, np.log(np.column_stack(x)), actual[k], audit)
    return total, len(points)


def verified_pairs(audit):
    d = Design(
        [0, 1, 2, 3],
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0, 2],
        [0, 1],
        PARENT.tolist(),
        Q.tolist(),
        [0.5, 0.5],
    )
    counts = np.zeros((1, 2, 4, 4), dtype=int)
    counts[0, 0, 0, 1] = counts[0, 1, 2, 3] = 1
    _, reference = fit(counts, audit)
    p, _, _ = learn(d, audit)
    audit.verify("K4_evidence", p.evidence + np.log(Q).sum(), reference.evidence)
    audit.verify("K4_mean", p.stats.mean, reference.mean)
    audit.verify("K4_second", np.diag(p.stats.second), reference.second)
    audit.verify("K4_cross", p.stats.second[0, 1], reference.cross)


def run():
    audit = Audit()
    verified_pairs(audit)
    results = [compare(d, audit) for d in cases()]
    if len(results) != 14 or max(t for t, _ in results) != 4140:
        raise ArithmeticError("incomplete oracle")
    return {
        "protocol": "K5_oracle",
        "eligible": False,
        "abstain": True,
        "publication": False,
        "cases": len(results),
        "partitions": sum(t for t, _ in results),
        "rates": sum(m for _, m in results),
        "errors": audit.errors,
        "underflow": audit.underflow,
    }


def output(build):
    sys.excepthook = lambda kind, *_: print(
        "private K5 failure", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _m, kind, *args, **kwargs: print(
        "K5 warning", kind.__name__, file=sys.stderr
    )
    record = json.dumps(build(), allow_nan=False)
    if len(record) > 262144:
        raise ValueError("excessive aggregate")
    print(record)


if __name__ == "__main__":
    output(run)
