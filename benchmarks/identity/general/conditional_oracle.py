"""F4 independent pointer products and explicit whole-partition sums."""

import json
import math
from collections import Counter
from decimal import localcontext
from itertools import combinations, product

import numpy as np

from . import conditional as c
from . import fitted_copy as f3
from . import fitted_oracle as ref

ERRORS = Counter()
COUNTS = Counter()


def compare(key, x, y):
    err = float(np.abs(np.asarray(x) - np.asarray(y)).max())
    if not err < 1e-10:
        raise ArithmeticError(key)
    ERRORS[key] = max(ERRORS[key], err)


def enumerate_cells(cross, rows, design):
    raw = []
    for tag in ref.EXPONENTS:
        w, _ = ref.ratios(cross, tag, rows)
        for lam in (0.25, 1.0, 4.0, 16.0):
            by_order = []
            for order in design:
                partitions, mass = ref.worlds(w, order, lam)
                by_order.append(mass)
            raw.append(by_order)
    return partitions, np.array(raw)


def selected(partitions, labels):
    key = np.array([labels.index(i) for i in labels])
    return np.all(partitions == key, axis=1)


def check_grid(grid, raw, keep):
    """Use disjoint sums on the grouped support for both event probabilities."""
    by_order = raw.sum(axis=2)
    total = by_order.sum(axis=1)
    true = raw[:, :, keep].sum(axis=2)
    false = raw[:, :, ~keep].sum(axis=2)
    expected = true.sum(axis=1) / total
    compare("reports", grid.reports, np.log(by_order.mean(axis=1)))
    compare("partition", grid.events[:, 0], np.log(expected))
    compare("other", grid.events[:, 1], np.log(false.sum(axis=1) / total))
    COUNTS["native_events"] += len(total)
    return float(abs((true / by_order).mean(axis=1) - expected).max())


def verify(cross, n):
    t = 3 if n == 4 else 4
    rows = (ref.ref.ROWS[1], ref.ref.ROWS[0], ref.ref.ROWS[3], ref.ref.ROWS[7])[:t]
    query = ref.ref.ROWS[:n]
    td, ud = ref.design(t), ref.design(n)
    pairs = list(combinations(range(n), 2))
    labels = [0, 1, 0, 1][:t]
    x, y = ref.data(cross, rows), ref.data(cross, query)
    train_parts, train_mass = enumerate_cells(cross, rows, td)
    test_parts, test_mass = enumerate_cells(cross, query, ud)
    learn = selected(train_parts, labels)
    train = c.native(x, labels, td)
    misplaced = check_grid(train, train_mass, learn)
    study = f3.compute(x, labels, y, pairs, td, ud)
    audit = c.Audit()
    forecasts, _ = c.predict(study, train, audit)
    d_t = train_mass.sum(axis=2).mean(axis=1)
    n_t = train_mass[:, :, learn].sum(axis=2).mean(axis=1)
    d_u = test_mass.sum(axis=2).mean(axis=1)
    blocks = test_mass.mean(axis=1) / d_u[:, None]
    compare("unit", blocks.sum(axis=1), 1)
    co = np.array([test_parts[:, i] == test_parts[:, j] for i, j in pairs])
    tails = np.stack((co, ~co)).astype(float)
    expected = {}
    for arm, raw in (
        ("CC", n_t / d_t),
        ("JC", n_t),
        ("CJ", n_t * d_u / d_t),
        ("JJ", n_t * d_u),
    ):
        weights = raw / math.fsum(raw)
        distribution = weights @ blocks
        expected[arm] = distribution
        f = forecasts[arm]
        compare("weights", f.weights, weights)
        compare("mixture", f.weights @ blocks, distribution)
        compare("total", math.fsum(distribution), 1)
        compare("tails", f.tails, tails @ distribution)
        compare("log_weights", np.exp(f.logs), raw)
        mean = tails[0] @ distribution
        variance = weights @ ((blocks @ tails[0].T - mean) ** 2)
        compare("variance", f.summary["mean_variance"], variance.mean())
        compare("max_variance", f.summary["max_variance"], variance.max())
        COUNTS["mixtures"] += 1
        COUNTS["partition_masses"] += len(distribution)
    frozen = {
        k: (f.weights.copy(), f.tails.copy(), f.logs.copy())
        for k, f in forecasts.items()
    }
    for truth in ([0] * n, list(range(n)), [i % 2 for i in range(n)]):
        keep = selected(test_parts, truth)
        held = c.native(y, truth, ud)
        misplaced = max(misplaced, check_grid(held, test_mass, keep))
        scored, _ = c.assess(study, forecasts, held, n, audit)
        for arm, key in expected.items():
            nll = -math.log(key[keep].item()) / n
            compare("loss", scored[arm]["per_row"], nll)
            compare("log_loss", scored[arm]["log_per_row"], math.log(nll))
            f = forecasts[arm]
            for a, b in zip((f.weights, f.tails, f.logs), frozen[arm], strict=True):
                if not np.array_equal(a, b) or a.flags.writeable:
                    raise ArithmeticError("prediction mutation")
            COUNTS["forecast_scores"] += 1
    return misplaced


def main():
    with localcontext() as ctx:
        ctx.prec = 70
        wrong = max(
            verify(cross, n) for cross, n in product((False, True), range(2, 9))
        )
    if not wrong > 1e-6:
        raise ArithmeticError("insensitive order control")
    print(
        json.dumps(
            {
                "protocol": "F4",
                "eligible": False,
                "abstain": True,
                "publication": False,
                "errors": dict(ERRORS),
                "max_error": max(ERRORS.values()),
                "wrong_order_gap": wrong,
                "forests": ref.COUNTS["forests"],
                "partitions": ref.COUNTS["partitions"],
                **COUNTS,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
