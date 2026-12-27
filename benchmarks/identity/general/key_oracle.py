"""K1 independent finite-support oracle. No counts or conditional DP from the solver."""

import json
import math
from functools import cache
from itertools import combinations

import numpy as np
from scipy.special import logsumexp, roots_legendre

from .key_model import RATES, solve


def worlds(n: int):
    if n == 1:
        yield (0,)
        return
    for smaller in worlds(n - 1):
        for i in range(max(smaller) + 2):
            yield (*smaller, i)


def blocks(z):
    return [tuple(i for i, v in enumerate(z) if v == k) for k in range(max(z) + 1)]


def reference(training, labels, observed, masses, rate):
    """Integrate products of row emissions over a separate latent draw per entity."""
    t, n = len(training), len(observed)
    # Row likelihood has degree one in r. Include both raw moments.
    grid, weights = roots_legendre((n + t + 4) // 2)
    if rate == "fixed":
        grid, weights = np.asarray([0.0]), np.asarray([2.0])
    r = (grid + 1) / 2
    weights = weights / 2
    support = np.asarray(masses + [1 - math.fsum(masses)])
    if not (support >= 0).all():
        raise ValueError("invalid test support")
    total = 0.0
    tails = np.zeros((math.comb(n, 2), 2))
    case_error = 0.0
    for depth in (1, 2):
        # A finite compound report, an explicit projection and a residual symbol.
        observed_mass = np.repeat(support / depth, depth)
        cell = np.repeat(np.arange(len(support)), depth)
        for h, q in enumerate(support):
            if q == 0:
                continue
            emissions = observed_mass[:, None] * (
                (1 - r) + (cell[:, None] == h) * r / q
            )
            case_error = max(case_error, float(np.max(abs(emissions.sum(axis=0) - 1))))

    @cache
    def likelihood(values):
        # Include the latent mass before exponentiating. At q=1e-190
        # two matching row factors overflow in ordinary product space.
        active = support > 0
        log_mass = np.log(support[active])[:, None]
        for key in values:
            likelihood = (1 - r) * support[key] + r * (
                np.arange(len(support))[:, None] == key
            )
            log_mass = log_mass + np.log(likelihood[active]) - math.log(support[key])
        integrated = np.exp(logsumexp(log_mass, axis=0))
        if not np.all(np.isfinite(integrated) & (integrated > 0)):
            raise ArithmeticError("nonfinite latent integral")
        return integrated

    prior = (
        np.prod(
            [likelihood(tuple(training[i] for i in block)) for block in blocks(labels)],
            axis=0,
        )
        * weights
    )
    fit = np.asarray([prior @ (r**i) for i in range(3)])
    posterior = np.zeros(3)
    count = 0
    mass_sum = 0.0
    queries = list(combinations(range(n), 2))
    for z in worlds(n):
        clusters = blocks(z)
        probability = (
            n ** len(clusters)
            * math.prod(math.factorial(len(b) - 1) for b in clusters)
            / math.prod(range(n, 2 * n))
        )
        total += probability
        value = prior * probability
        for b in clusters:
            value = value * likelihood(tuple(observed[i] for i in b))
        moment = np.asarray([value @ (r**i) for i in range(3)])
        posterior += moment
        mass_sum += moment[0]
        for j, (a, b) in enumerate(queries):
            tails[j, int(z[a] != z[b])] += moment[0]
        count += 1
    Z = math.fsum(tails[0])
    observations = np.asarray(fit) / fit[0]
    observations[0] = math.log(fit[0])
    prediction = posterior / Z
    prediction[0] = math.log(Z / fit[0])
    norm = max(
        case_error,
        abs(total - 1),
        abs(mass_sum / Z - 1),
        float(np.max(abs(tails.sum(axis=1) / Z - 1))),
    )
    return observations, prediction, tails / Z, norm, count


def run() -> dict:
    count = 0
    cases = 0
    errors = {
        "normalization": 0.0,
        "evidence_moments": 0.0,
        "pair": 0.0,
        "log_tail": 0.0,
    }

    def update(name, value):
        if not math.isfinite(value) or value >= 1e-10:
            raise ArithmeticError("oracle discrepancy " + name)
        errors[name] = max(errors[name], float(value))

    for rate in RATES:
        for t, z, u, q in [
            ([0, 0], [0, 0], [0, 0], [1.0]),
            ([0, 1], [0, 1], [0, 1, 2], [0.4, 0.15, 0.25]),
            ([0, 1, 0], [0, 0, 1], [0, 1, 1, 0], [0.15, 0.85]),
            ([0, 1, 0], [0, 1, 0], [1, 1, 1, 1, 0], [0.6, 0.25]),
            ([0, 0, 1], [0, 1, 1], [2, 1, 2, 1, 0, 3], [0.2, 0.1, 0.3, 0.2]),
            ([0, 1, 1, 0], [0, 1, 0, 0], [0, 2, 1, 1, 0, 2, 0], [0.2, 0.1, 0.3]),
            (
                [0, 1, 2, 0, 1],
                [0, 0, 0, 1, 1],
                [2, 3, 1, 1, 0, 2, 0, 4],
                [0.12, 0.1, 0.3, 0.25, 0.07],
            ),
            ([0, 0], [0, 1], [1, 1], [0.3, 1e-190]),
        ]:
            truth, pred, est, err, size = reference(t, z, u, q, rate)
            count += size
            cases += 1
            actual = solve(t, z, u, q, rate)
            tails = np.column_stack(actual.pairs(list(combinations(range(len(u)), 2))))
            update("normalization", err)
            update("evidence_moments", np.max(abs(truth - actual.audit["training"])))
            update("evidence_moments", np.max(abs(pred - actual.audit["prediction"])))
            update("pair", np.max(abs(est - tails)))
            update("log_tail", np.max(abs(np.log(est) - np.log(tails))))
            permutation = list(reversed(range(len(u))))
            # Renumber after permutation so U-only keys remain canonical.
            index = {i: i for i in sorted(set(t))}
            moved = [index.setdefault(u[i], len(index)) for i in permutation]
            mirror = solve(t, z, moved, [q[i] for i in index], rate)
            rev = [
                (len(u) - 1 - j, len(u) - 1 - i)
                for i, j in combinations(range(len(u)), 2)
            ]
            other = np.column_stack(mirror.pairs(rev))
            update("log_tail", np.max(abs(np.log(tails) - np.log(other))))
    return {
        "protocol": "K1",
        "cases": cases,
        "partitions": count,
        "errors": errors,
        "eligible": False,
        "abstain": True,
        "publication": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
