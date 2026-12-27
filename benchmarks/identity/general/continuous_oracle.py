"""Independent positive expansion of verified-pair likelihoods under K4."""

import math
from itertools import product

import numpy as np
from scipy.special import betainc, betaincc, betaln, logsumexp

from . import continuous_rates as cr


def reference():
    q = np.array([0.125, 0.375, 0.25, 0.25])
    coarse = (np.arange(4) // 2)[:, None] == (np.arange(4) // 2)
    b = 0.5 * (q + (q * coarse) / (q * coarse).sum(axis=1, keepdims=True))
    d = np.diag(q)
    return b, d, np.stack([b.T @ d @ b, b.T @ d + d @ b, d], axis=-1)


def coefficients(pairs, matrix):
    """Log coefficients only on reachable powers. Overlap sums both orientations."""
    logs = np.zeros(1)
    for x, y in pairs:
        nxt = np.full(len(logs) + 2, -np.inf)
        for j, c in enumerate(matrix[x, y]):
            if c > 0:
                v = nxt[j : j + len(logs)]
                np.logaddexp(v, logs + math.log(c), out=v)
        logs = nxt
    return np.flatnonzero(np.isfinite(logs)), logs[np.isfinite(logs)]


def integrate(poly, m, a, b, audit):
    k, logs = poly
    left, right = a + k, b + 2 * m - k
    terms = logs + betaln(left, right) - betaln(a, b)
    norm = logsumexp(terms)
    w = audit.positive("expansion_nodes", np.exp(terms - norm))
    ex = left / (left + right)
    var = ex * (1 - ex) / (left + right + 1)
    mean = w @ ex
    tails = []
    for f in (betainc, betaincc):
        inc = audit.positive("beta_terms", f(left[:, None], right[:, None], cr.POINTS))
        tails.append(w @ inc)
    return np.r_[norm, mean, w @ (ex**2 + var), w @ (var + (ex - mean) ** 2)], np.stack(
        tails, axis=-1
    )


def tables(data):
    counts = np.zeros((len(data), 2, 4, 4), dtype=int)
    for r, case in enumerate(data):
        for s, stream in enumerate(case):
            for x, y in stream:
                counts[r, s, x, y] += 1
    return counts


def direct_grid(counts, b, d, audit):
    logs = []
    rates = np.array(list(product([0.25, 0.75], repeat=2)))
    for pair, mass in zip(rates, [5, 3, 3, 5], strict=True):
        ll = math.log(mass / 16)
        for s, f in enumerate(pair):
            kernel = f * np.eye(4) + (1 - f) * b
            ll = ll + (counts[:, s] * np.log(kernel.T @ d @ kernel)).sum(axis=(1, 2))
        logs.append(ll)
    z = logsumexp(logs, axis=0)
    w = audit.positive("direct_grid", np.exp(np.array(logs).T - z[:, None]))
    return z, w @ rates, w @ (rates**2), w @ rates.prod(axis=1)


def check(data, audit):
    m = len(data[0][0])
    counts = tables(data)
    grid, fitted = cr.fit(counts, audit, oracle=True)
    b, d, matrix = reference()
    expected = direct_grid(counts, b, d, audit)
    for actual, target in zip(
        (grid.evidence, grid.mean, grid.second, grid.cross), expected, strict=True
    ):
        audit.verify("direct_grid", actual, target)
    if m == 0:
        for pair in cr.PAIRS:
            audit.verify("prior", grid.predict(*pair), fitted.predict(*pair))
    cache = {}
    states = []
    cdf = []
    for h, (a, beta) in enumerate(((1.5, 2.5), (2.5, 1.5))):
        for case in data:
            for stream in case:
                if (stream, h) not in cache:
                    cache[stream, h] = integrate(
                        coefficients(stream, matrix), m, a, beta, audit
                    )
        parts = np.array([[cache[w, h][0] for w in case] for case in data])
        tail = np.array([[cache[w, h][1] for w in case] for case in data])
        p = fitted.states[h]
        for j, value in enumerate((p.evidence, p.mean, p.second, p.variance)):
            audit.verify("expansion_state", value, parts[:, :, j])
        states.append(parts)
        cdf.append(tail)
    state = np.stack(states, axis=1)
    scores = state[:, :, :, 0].sum(axis=-1) - math.log(2)
    z = logsumexp(scores, axis=1)
    w = np.exp(scores - z[:, None])
    audit.verify("expansion", fitted.evidence, z)
    audit.verify("expansion", fitted.weights, w)
    audit.verify(
        "expansion", fitted.cross, (w * state[:, :, :, 1].prod(axis=-1)).sum(axis=1)
    )
    for j, value in enumerate((fitted.mean, fitted.second), 1):
        audit.verify(
            "expansion", value, (w[:, :, None] * state[:, :, :, j]).sum(axis=1)
        )
    for i, t in enumerate(cr.POINTS):
        raw, answer = cr.tails(counts, (t, t), fitted, audit, oracle=True)
        reference_cdf = np.stack(cdf, axis=1)[:, :, :, i]
        audit.positive("beta_tails", reference_cdf, required=True)
        audit.verify("beta", raw, reference_cdf)
        audit.verify("beta", answer, (w[:, :, None, None] * reference_cdf).sum(axis=1))
        rev = cr.admit(counts, True)[0]
        other, second = cr.split(rev, m + 32, (t, t), fitted, audit)
        audit.verify("beta", other, reference_cdf)
        audit.verify("beta", second, (w[:, :, None, None] * reference_cdf).sum(axis=1))
    for s, t in cr.PAIRS:
        # Draw once per shared state, including conditional rate variance for repeats.
        predictions = []
        for h in range(2):
            u, v = state[:, h, s, 1], state[:, h, t, 1]
            joint = state[:, h, s, 2] if s == t else u * v
            predicted = sum(
                coef[:, None, None] * channel
                for coef, channel in zip(
                    (1 - u - v + joint, u - joint, v - joint, joint),
                    (b.T @ d @ b, d @ b, b.T @ d, d),
                    strict=True,
                )
            )
            predictions.append(w[:, h, None, None] * predicted)
        audit.verify("predictive", fitted.predict(s, t), sum(predictions))
    for model, reflected in zip(
        (grid, fitted), cr.fit(counts[:, ::-1], audit, oracle=True), strict=True
    ):
        audit.verify("reversal", model.mean, reflected.mean[:, ::-1])
        audit.verify("reversal", model.second, reflected.second[:, ::-1])
        audit.verify("reversal", model.cross, reflected.cross)
        audit.verify("reversal", model.evidence, reflected.evidence)
    return len(data)


def run():
    audit = cr.Audit()
    keys = list(product(range(4), repeat=2))
    sizes = [
        check([((), ())], audit),
        check([((x,), (y,)) for x, y in product(keys, repeat=2)], audit),
    ]
    sequences = ("0013221033231130", "2311013320112213")
    for m in (2, 4, 16, 128, 512):
        case = tuple(
            tuple((int(seq[2 * (i % 8)]), int(seq[2 * (i % 8) + 1])) for i in range(m))
            for seq in sequences
        )
        sizes.append(check([case], audit))
    return {
        "sizes": sizes,
        "points": cr.POINTS,
        "errors": audit.errors,
        "underflow": audit.underflow,
    }


if __name__ == "__main__":
    cr.output(run)
