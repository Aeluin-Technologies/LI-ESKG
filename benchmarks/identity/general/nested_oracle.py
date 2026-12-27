"""Direct finite observation and canonical partition sums for K2."""

import json
import math
from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.special import logsumexp

from .key_model import Dictionary, solve
from .key_oracle import blocks, worlds
from .nested_model import CELLS, PRIORS, Design, combine, design
from .sources import Row


def cases():
    # The first four fine keys are all represented in T. One latent
    # parent and several children occur outside the reported support.
    d = Design(
        [0, 1, 2, 3],
        [0, 0, 1, 0],
        [0, 1, 1, 0],
        [],
        [],
        [0, 0, 0, 1],
        [0.07, 0.12, 0.02, 0.15],
        [0.29, 0.5],
    )
    for seq in (
        [0, 1],
        [0, 1, 0],
        [0, 1, 2, 3],
        [0, 1, 3, 3, 3],
        [1, 1, 1, 0, 3, 2],
        [0, 1, 2, 3, 0, 3, 1],
        [0, 0, 1, 2, 1, 1, 3, 3],
    ):
        yield replace(
            d, observed=list(seq), sources=[(i // 2 + i) % 2 for i in range(len(seq))]
        )
    yield replace(
        d, observed=[1, 1, 1, 2, 0, 3], sources=[1] * 6, train_sources=[1] * 4
    )
    yield replace(
        d, observed=[0, 0, 3], sources=[0, 1, 1], fine=[1e-190, 0.12, 0.02, 0.15]
    )
    yield replace(
        d,
        observed=[0, 1, 3],
        sources=[0, 1, 0],
        fine=[1e-190, 2e-190, 3e-190, 0.2],
        coarse=[1e-189, 0.25],
    )
    yield Design([0, 0], [0, 0], [0, 1], [0] * 5, [0, 0, 1, 0, 1], [0], [1.0], [1.0])
    yield Design(
        [0, 1, 2, 3, 4, 5],
        [0, 0, 1, 1, 1, 2],
        [0, 1, 1, 1, 0, 1],
        [0, 2, 1, 3, 5, 4, 1, 0],
        [0, 0, 1, 1, 1, 0, 1, 1],
        [0, 0, 1, 1, 2, 3],
        [0.03, 0.04, 0.05, 0.06, 0.07, 0.08],
        [0.1, 0.12, 0.2, 0.3],
    )
    rows = tuple(
        Row(i, i % 2, x)
        for i, x in enumerate(
            [(None, ""), ("", ""), (None, "é"), ("海", "abc"), ("海", "xyz")]
        )
    )
    for depth in ((3, 0), (0, 3)):
        yield design(Dictionary(rows), rows, [0, 0, 1, 1, 2], rows + rows[:2], depth)


def direct(d):
    # Expand all omitted probability into distinct anonymous support
    # points. The report marginal and latent distribution coincide.
    masses = list(d.fine)
    parent = list(d.parent)
    for i, prob in enumerate(d.coarse):
        extra = prob - math.fsum(
            q for h, q in zip(d.parent, d.fine, strict=True) if h == i
        )
        if extra > 0:
            masses.append(extra)
            parent.append(i)
    extra = 1.0 - math.fsum(d.coarse)
    if extra > 0:
        parent.append(len(d.coarse))
        masses.append(extra)
    q = np.array(masses)
    same = np.eye(len(q))
    coarse = np.equal.outer(parent, parent)
    frequency = coarse @ q
    log_q = np.log(q)
    rates = np.array(
        [
            [0.5, 0.5, 0],
            [0.25, 0.25, 1 / 3],
            [0.5, 0.5, 0.5],
            [0.25, 0.25, 0.5],
            [0.25, 0.75, 0.5],
            [0.75, 0.25, 0.5],
            [0.75, 0.75, 0.5],
        ]
    )
    transitions = []
    norm = 0.0
    for source in (0, 1):
        f = rates[:, source, None, None]
        c = rates[:, 2, None, None]
        # Absolute row probabilities by latent atom, including the
        # background. Divide after constructing and checking emissions.
        prob = f * same + (1.0 - f) * (
            c * coarse * q[None, :] / frequency[:, None] + (1.0 - c) * q
        )
        norm = max(norm, float(np.max(abs(prob.sum(axis=2) - 1.0))))
        transitions.append(np.log(prob) - log_q)

    def score(keys, sources):
        return np.array(
            [transitions[s][:, :, h] for s, h in zip(sources, keys, strict=True)]
        )

    def emission(x, b):
        return logsumexp(log_q + x[list(b)].sum(axis=0), axis=1)

    t = score(d.training, d.train_sources)
    u = score(d.observed, d.sources)
    fit = sum(emission(t, b) for b in blocks(d.labels))
    n = len(u)
    queries = list(combinations(range(n), 2))
    loc = {}
    terms = []
    labels = []
    prior = []
    for z in worlds(n):
        cluster = blocks(z)
        p = (
            n ** len(cluster)
            * math.prod(math.factorial(len(b) - 1) for b in cluster)
            / math.prod(range(n, 2 * n))
        )
        for b in cluster:
            if b not in loc:
                loc[b] = emission(u, b)
        prior.append(p)
        terms.append(math.log(p) + sum(loc[b] for b in cluster))
        labels.append([z[i] == z[j] for i, j in queries])
    norm = max(norm, abs(math.fsum(prior) - 1.0))
    terms = np.array(terms)
    tails = {}
    log_u = logsumexp(terms, axis=0)
    weights = {
        name: w
        for name, w in zip(
            (
                "joint",
                "equal",
                "partial",
                "low_low",
                "low_high",
                "high_low",
                "high_high",
            ),
            np.eye(7),
            strict=True,
        )
    }
    weights["pooled"] = np.array([0, 0, 0, 0.5, 0, 0, 0.5])
    weights["hierarchical"] = np.array([0, 0, 0, 5, 3, 3, 5]) / 16
    for name, w in weights.items():
        valid = w > 0
        base = fit[valid] + np.log(w[valid])
        train = logsumexp(base)
        post = logsumexp(base + log_u[valid])
        posterior = logsumexp(terms[:, valid] + base, axis=1) - post
        norm = max(norm, abs(float(np.exp(posterior).sum()) - 1))
        logs = np.array(
            [
                [logsumexp(posterior[mask]), logsumexp(posterior[~mask])]
                for mask in np.asarray(labels).T
            ]
        )
        mom = []
        for x in (base, base + log_u[valid]):
            a = np.exp(x - logsumexp(x))
            mom.append([a @ (rates[valid, :2] ** i) for i in [1, 2]])
        tails[name] = (train, post - train, logs, mom)
    return queries, tails, norm, len(prior)


def run():
    errors = dict.fromkeys(
        [
            "normalization",
            "evidence",
            "tails",
            "log_tails",
            "moments",
            "control",
            "single_source",
            "permutation",
        ],
        0.0,
    )

    def check(name, x, y):
        e = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
        if not math.isfinite(e) or e >= 1e-10:
            raise ArithmeticError("K2 discrepancy " + name)
        errors[name] = max(errors[name], e)

    total = 0
    count = 0
    for d in cases():
        queries, ref, norm, num = direct(d)
        check("normalization", norm, 0)
        total += num
        count += 1
        legacy = solve(d.training, d.labels, d.observed, d.fine, "fixed")
        prev = {}
        for repeat in (False, True):
            perm = (
                replace(d, observed=d.observed[::-1], sources=d.sources[::-1])
                if repeat
                else d
            )
            pairs = (
                [(len(d.observed) - 1 - j, len(d.observed) - 1 - i) for i, j in queries]
                if repeat
                else queries
            )
            estimates = {k: perm.solve(k) for k in CELLS}
            estimates.update({k: combine(estimates, k) for k in PRIORS})
            check("control", estimates["joint"].pairs(pairs), legacy.pairs(queries))
            if len(set(d.sources + d.train_sources)) == 1:
                check(
                    "single_source",
                    estimates["pooled"].pairs(pairs),
                    estimates["hierarchical"].pairs(pairs),
                )
            for name, estimate in estimates.items():
                t, u, logs, mom = ref[name]
                check(
                    "evidence",
                    [estimate.audit["training"], estimate.audit["prediction"]],
                    [t, u],
                )
                if name in PRIORS:
                    check(
                        "moments",
                        [
                            estimate.audit[k + "_moments"]
                            for k in ("training", "prediction")
                        ],
                        mom,
                    )
                tails = np.asarray(estimate.pairs(pairs)).T
                check("tails", tails, np.exp(logs))
                check("log_tails", np.log(tails), logs)
                if repeat:
                    check("permutation", prev[name], tails)
                prev[name] = tails
    return {
        "protocol": "K2",
        "cases": count,
        "partitions": total,
        "errors": errors,
        "abstain": True,
        "publication": False,
        "eligible": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
