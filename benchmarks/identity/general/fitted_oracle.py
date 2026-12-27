"""F3 verification by independent event sums, pointer enumeration and double sums."""

import json
import math
from collections import Counter
from decimal import Decimal, localcontext
from functools import cache
from itertools import combinations, product

import numpy as np

from . import fitted_copy as fc
from . import token_oracle as ref

EXPONENTS = ("half", "unit", "three_halves", "double")
CELLS = list(product(EXPONENTS, (0.25, 1.0, 4.0, 16.0)))
ERRORS = Counter()
COUNTS = Counter()


def compare(key: str, x, y) -> None:
    error = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
    if not error < 1e-10:
        raise ArithmeticError(key)
    ERRORS[key] = max(ERRORS[key], error)


def number(q) -> Decimal:
    return Decimal(q.numerator) / Decimal(q.denominator)


@cache
def powered(cross, tag, key):
    return number(ref.tilt(cross, "joint", key)) ** (
        Decimal(EXPONENTS.index(tag) + 1) / 2
    )


@cache
def z(cross, tag, parent, mask):
    return sum(
        number(mass) * powered(cross, tag, key)
        for key, mass in ref.events(parent, mask).items()
    )


def data(cross, rows):
    return {
        "training": ref.TRAIN,
        "groups": ref.GROUPS,
        "rows": rows,
        "design": {"Cross": ref.SOURCES} if cross else "All",
        **ref.tc.BUDGET,
    }


def ratios(cross, tag, rows):
    out = np.zeros((len(rows), len(rows)))
    for i, x in enumerate(rows):
        for j, h in enumerate(rows):
            if i != j:
                k = ref.levels(h, x)
                out[i, j] = float(
                    powered(cross, tag, k)
                    / z(cross, tag, h, tuple(v is not None for v in k))
                )
    w, root, _ = fc.channel(data(cross, rows), tag)
    compare("directed", w, out)
    expected = math.fsum(
        math.log(float(f.mass(x)))
        for row in rows
        for f, x in zip(ref.FIELDS, row, strict=True)
        if x is not None
    )
    compare("log_root", root, expected)
    return out, expected


def normalization(cross, tag):
    h = ref.TRAIN[0]
    control = []
    for mask in product((False, True), repeat=2):
        mass = ref.events(h, mask)
        children = list(
            product(
                *[
                    (("?",), s[:1], s[::-1], s) if active else (None,)
                    for s, active in zip(h, mask, strict=True)
                ]
            )
        )
        keys = [ref.levels(h, x) for x in children]
        if len(set(keys)) != len(keys) or set(keys) != set(mass):
            raise ArithmeticError("support")
        w, _, _ = fc.channel(data(cross, [h, *children]), tag)
        compare(
            "normalization",
            math.fsum(float(mass[k]) * v for k, v in zip(keys, w[1:, 0], strict=True)),
            1.0,
        )
        control.append(float(abs(1 - z(cross, tag, h, mask))))
        COUNTS["mask_checks"] += 1
    if max(control) < 1e-5:
        raise ArithmeticError("normalizer control")
    for j, f in enumerate(ref.FIELDS):
        rare = (None, ref.RARE) if j else (ref.RARE, None)
        _, root, _ = fc.channel(data(cross, [rare, (None, None)]), tag)
        compare("rare_relative", math.exp(root) / float(f.mass(ref.RARE)), 1)
    return max(control)


@cache
def pointers(order):
    """Classify every acyclic pointer vector by first original index of each class."""
    n = len(order)
    parent = np.array(list(product(*(range(i + 1) for i in range(n)))))
    labels = np.zeros_like(parent)
    for i, c in enumerate(order):
        previous = np.array(order)[parent[:, i]]
        labels[:, c] = np.where(
            parent[:, i] == i, c, labels[np.arange(len(parent)), previous]
        )
    canonical = np.column_stack(
        [np.argmax(labels == column[:, None], axis=1) for column in labels.T]
    )
    unique, index = np.unique(canonical, axis=0, return_inverse=True)
    if len(unique) != ref.BELLS[n] or len(labels) != math.factorial(n):
        raise ArithmeticError("coverage")
    return parent, unique, index


def worlds(w, order, lamb):
    parent, labels, index = pointers(tuple(order))
    theta = len(order) * lamb
    mass = np.ones(len(parent))
    for i, c in enumerate(order):
        mass *= np.where(
            parent[:, i] == i, theta, w[c, np.array(order)[parent[:, i]]]
        ) / (theta + i)
    block = np.bincount(index, weights=mass)
    COUNTS["forests"] += len(parent)
    COUNTS["partitions"] += len(labels)
    if not np.all(block > 0):
        raise ArithmeticError("lost partition")
    return labels, block


def design(n):
    rows = list(range(n))
    return [rows, rows[::-1], rows]


def verify(cross, n):
    t = 3 if n == 4 else 4
    learn = (ref.ROWS[1], ref.ROWS[0], ref.ROWS[3], ref.ROWS[7])[:t]
    predict = ref.ROWS[:n]
    labels = [0, 1, 0, 1][:t]
    td, ud = design(t), design(n)
    pairs = list(combinations(range(n), 2))
    study = fc.compute(data(cross, learn), labels, data(cross, predict), pairs, td, ud)
    training = []
    testing = []
    for i, (tag, lamb) in enumerate(CELLS):
        wt, rt = ratios(cross, tag, learn)
        wu, ru = ratios(cross, tag, predict)
        cell = study.cells[i]
        train = []
        test = []
        for o in td:
            a, b = worlds(wt, o, lamb)
            train.append(float(b[np.all(a == labels, axis=1)].item()))
        for o in ud:
            support, part = worlds(wu, o, lamb)
            test.append(part)
            # Apply the labelled algorithm to each partition and recover
            # the unrestricted evidence by summing those labelled masses.
            evaluated = np.exp([fc.labelled(wu, o, s, lamb) for s in support])
            compare("partition", evaluated, part)
            compare("unlabelled", math.fsum(evaluated), math.fsum(part))
        order_masses = np.sum(test, axis=1)
        compare("training", cell.train, math.log(math.fsum(train) / len(td)))
        compare("prediction", cell.predict, math.log(math.fsum(order_masses) / len(ud)))
        compare("order", cell.orders, order_masses / math.fsum(order_masses))
        training.append(train)
        testing.append(test)
        COUNTS["cells"] += 1
    valid = np.array([support[:, i] == support[:, j] for i, j in pairs])
    tails = np.stack((valid, ~valid)).astype(float)
    training = np.array(training)
    testing = np.array(testing)
    for name, ids in {
        "fixed": [5],
        "distortion": [1, 5, 9, 13],
        "cardinality": [4, 5, 6, 7],
        "joint": list(range(16)),
    }.items():
        arm = study.arms[name]
        # Independent order double sum, uniform within each of the three axes.
        terms = training[ids, :, None, None] * testing[ids, None, :, :]
        raw = terms.sum(axis=(1, 2))
        marginal = raw.sum(axis=0) / terms.sum()
        weights = raw.sum(axis=1) / terms.sum()
        within = raw / raw.sum(axis=1, keepdims=True)
        theta = training[ids].sum(axis=1)
        mixed = tails @ marginal
        compare("training_weight", arm.fit, theta / theta.sum())
        compare("predictive_weight", arm.posterior, weights)
        compare("mixed_partition", arm.posterior @ within, marginal)
        compare("unit", math.fsum(marginal), 1.0)
        compare("tails", arm.tails, mixed)
        compare(
            "variance", arm.variance, weights @ ((within @ tails[0].T - mixed[0]) ** 2)
        )
        compare(
            "log_labelled",
            arm.summary["log_labelled"],
            rt + math.log(theta.mean() / len(td)),
        )
        compare(
            "log_evidence",
            arm.summary["log_evidence"],
            ru + math.log(terms.sum() / theta.sum() / len(ud)),
        )
        joint = terms.sum(axis=(1, 3)) / terms.sum()
        compare("joint_weight", arm.summary["max_joint_weight"], joint.max())
        compare(
            "effective_joint",
            arm.summary["effective_joint"],
            1 / np.square(joint).sum(),
        )
        COUNTS["mixtures"] += 1
        COUNTS["mixed_partitions"] += len(support)


def main():
    with localcontext() as ctx:
        ctx.prec = 70
        omitted = [
            normalization(cross, tag)
            for cross, tag in product((False, True), EXPONENTS)
        ]
        for cross, n in product((False, True), range(2, 9)):
            verify(cross, n)
    print(
        json.dumps(
            {
                "protocol": "F3",
                "eligible": False,
                "abstain": True,
                "publication": False,
                "errors": dict(ERRORS),
                "max_error": max(ERRORS.values()),
                "min_control": min(omitted),
                **COUNTS,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
