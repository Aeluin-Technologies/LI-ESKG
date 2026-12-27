"""Independent exact event sums and forest enumeration for F2."""

import json
import math
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product

import numpy as np

from . import token_copy as tc

TRAIN = (
    (("a", "b"), ("x", "y")),
    (("a", "a"), ("y",)),
    (("b",), ("x",)),
    (("a", "b"), ()),
    (("b", "a"), ("x", "y")),
    (("a", "b"), ("x", "y")),
    (None, ("z",)),
    ((), None),
)
GROUPS = (0, 0, 1, 1, 2, 2, 3, 4)
SOURCES = (0, 1) * 4
RARE = ("𐤀" * 8,) * 5
ROWS = (
    (("a",), ("y",)),
    (("a", "a", "a"), ("y", "x")),
    ((), None),
    (("b", "a"), ("y", "y")),
    (None, None),
    (RARE, RARE),
    (None, ()),
    (("a", "b"), ("x",)),
)
BELLS = (1, 1, 2, 5, 15, 52, 203, 877, 4140)


def category(h, x):
    if h is None or x is None:
        return None
    if h == x:
        return 3
    hits = sum(v in h for v in x)
    if not hits:
        return 0
    return 2 if 3 * hits >= 2 * max(len(h), len(x)) else 1


def levels(parent, child):
    return tuple(category(h, x) for h, x in zip(parent, child, strict=True))


class Field:
    """Sum over actual child strings modulo a single outside atom per parent."""

    def __init__(self, rows):
        self.rows = rows
        self.count = Counter(v for row in rows for v in row)
        self.length = Counter(map(len, rows))

    def atom(self, v):
        return (self.count[v] + Q(1, 8 * 1112063 ** len(v))) / (1 + self.count.total())

    def scale(self, m):
        return Q(1 + self.length[m], 2 * (6 + len(self.rows)))

    def mass(self, x):
        return Q(self.rows.count(x), 2 * len(self.rows)) + self.scale(
            len(x)
        ) * math.prod(map(self.atom, x))

    def events(self, h):
        if h is None:
            return {None: Q(1)}
        weights = {v: self.atom(v) for v in h}
        weights[None] = 1 - sum(weights.values())
        mass = Counter()
        for row in self.rows:
            mass[category(h, row)] += Q(1, 2 * len(self.rows))
        for m in range(6):
            for x in product(weights, repeat=m):
                mass[category(h, x)] += self.scale(m) * math.prod(weights[v] for v in x)
        if mass.total() != 1 or min(mass.values()) <= 0 or mass[3] != self.mass(h):
            raise ArithmeticError("invalid event sum")
        return mass


FIELDS = tuple(
    Field(tuple(x for x in column if x is not None))
    for column in zip(*TRAIN, strict=True)
)


def class_counts(cross):
    counts = [Counter({k: 2 for k in product(range(4), repeat=2)}) for _ in range(2)]
    for i, j in product(range(len(TRAIN)), repeat=2):
        if i == j or (cross and SOURCES[i] == SOURCES[j]):
            continue
        key = levels(TRAIN[i], TRAIN[j])
        if None not in key:
            counts[GROUPS[i] == GROUPS[j]][key] += 1
    return counts


@cache
def tilt(cross, arm, key):
    def value(c):
        def include(v, k):
            if k is None:
                return True
            return (v == 3) == (k == 3) if arm == "equality" else v == k

        margins = [
            Q(sum(m for s, m in c.items() if include(s[i], k)), c.total())
            for i, k in enumerate(key)
        ]
        independent = math.prod(margins)
        if arm == "joint" and None not in key:
            return (Q(c[key], c.total()) + independent) / 2
        return independent

    other, same = class_counts(cross)
    return value(same) / value(other)


@cache
def events(parent, mask):
    a, b = (
        f.events(h if active else None)
        for f, h, active in zip(FIELDS, parent, mask, strict=True)
    )
    return {(i, j): x * y for i, x in a.items() for j, y in b.items()}


@cache
def normalizer(cross, arm, parent, mask):
    return sum(v * tilt(cross, arm, k) for k, v in events(parent, mask).items())


def conditional(cross, arm, parent, child):
    key = levels(parent, child)
    return tilt(cross, arm, key) / normalizer(
        cross, arm, parent, tuple(i is not None for i in key)
    )


def channel(cross, arm, rows):
    return tc.channel(
        {
            "training": TRAIN,
            "groups": GROUPS,
            "rows": rows,
            "arm": arm,
            "design": {"Cross": SOURCES} if cross else "All",
            **tc.BUDGET,
        }
    )


def normalization(cross, arm):
    """Cover every category for each present field using explicit representatives."""
    parent = TRAIN[0]
    errors = []
    unnormalized = []
    for mask in product((False, True), repeat=2):
        mass = events(parent, mask)
        representatives = tuple(
            (("?",), h[:1], h[::-1], h) if active else (None,)
            for h, active in zip(parent, mask, strict=True)
        )
        children = list(product(*representatives))
        keys = [levels(parent, x) for x in children]
        if set(keys) != set(mass) or len(keys) != len(mass):
            raise ArithmeticError("incomplete partition of support")
        w, _, _ = channel(cross, arm, [parent, *children])
        errors.append(
            abs(
                math.fsum(
                    a * float(mass[k]) for a, k in zip(w[1:, 0], keys, strict=True)
                )
                - 1
            )
        )
        unnormalized.append(float(abs(1 - normalizer(cross, arm, parent, mask))))
    if max(unnormalized) <= 1e-5:
        raise ArithmeticError("missing normalizer control is insensitive")
    return max(errors), max(unnormalized)


def worlds(w, order):
    """Sum prior times relative emission over all possible pointer vectors."""
    n = len(order)
    out = defaultdict(list)
    for pointers in product(*(range(i + 1) for i in range(n))):
        labels = [0] * n
        weight = 1.0
        for i, j in enumerate(pointers):
            child = order[i]
            labels[child] = child if i == j else labels[order[j]]
            weight *= (n if i == j else w[child][order[j]]) / (n + i)
        ids = {}
        out[tuple(ids.setdefault(t, len(ids)) for t in labels)].append(weight)
    if len(out) != BELLS[n]:
        raise ArithmeticError("incorrect support")
    return {k: math.fsum(v) for k, v in out.items()}


def partition_probability(w, order, labels):
    n = len(order)
    total = 1.0
    for i, c in enumerate(order):
        same = [w[c, h] for h in order[:i] if labels[c] == labels[h]]
        total *= (sum(same) if same else n) / (n + sum(w[c, h] for h in order[:i]))
    return total


def verify(cross, arm, n):
    rows = ROWS[:n]
    w, root, meta = channel(cross, arm, rows)
    other, same = class_counts(cross)
    if (meta["linked"], meta["unlinked"]) != (
        (same.total() - 32) // 2,
        (other.total() - 32) // 2,
    ):
        raise ArithmeticError("incorrect training class sizes")
    factors = [
        float(f.mass(x))
        for row in rows
        for f, x in zip(FIELDS, row, strict=True)
        if x is not None
    ]
    expected = math.fsum(map(math.log, factors))
    ref = [
        [
            float(conditional(cross, arm, h, x)) if i != j else 0.0
            for j, h in enumerate(rows)
        ]
        for i, x in enumerate(rows)
    ]
    errors = {"log_root": abs(root - expected), "density": float(np.abs(w - ref).max())}
    order = list(range(n))
    design = [order, order[::-1], order]
    queries = list(combinations(order, 2))
    masses = defaultdict(float)
    constants = []
    deviations = []
    for o in design:
        partitions = worlds(ref, o)
        z = math.fsum(partitions.values())
        constants.append(z)
        normalized = []
        for labels, mass in partitions.items():
            masses[labels] += mass
            p = partition_probability(w, o, labels)
            deviations.append(abs(p - mass / z))
            normalized.append(p)
        deviations.append(abs(math.fsum(normalized) - 1))
    errors["partition"] = max(deviations)
    (p, c), info = tc.solve(w, root, design, queries)
    total = math.fsum(constants)
    errors["evidence"] = abs(
        info["log_evidence"] - expected - math.log(total / len(design))
    )
    errors["order"] = abs(info["max_weight"] - max(constants) / total)
    errors["tails"] = max(
        abs(
            value
            - math.fsum(
                m for labels, m in masses.items() if (labels[i] == labels[j]) == match
            )
            / total
        )
        for match, tail in ((True, p), (False, c))
        for value, (i, j) in zip(tail, queries, strict=True)
    )
    return errors


def tiny():
    """Recover a single tiny field probability from log B, never a product."""
    differences = []
    for i, f in enumerate(FIELDS):
        exact = float(f.mass(RARE))
        row = (RARE, None) if i == 0 else (None, RARE)
        _, log, _ = channel(True, "joint", [row, (None, None)])
        if not 0 < exact < 1e-240:
            raise ArithmeticError("expected a tiny representable mass")
        differences.append(abs(math.exp(log) / exact - 1))
    return max(differences)


def main():
    maximum = {"rare_relative": tiny()}
    omitted = []
    counts = Counter()
    for cross, arm in product((False, True), tc.ARMS):
        error, control = normalization(cross, arm)
        maximum["normalization"] = max(error, maximum.get("normalization", 0))
        omitted.append(control)
        counts["support_checks"] += 4
        for n in range(2, 9):
            counts["problems"] += 1
            counts["forests"] += 3 * math.factorial(n)
            counts["partitions"] += 3 * BELLS[n]
            for k, delta in verify(cross, arm, n).items():
                if not 0 <= delta < 1e-10:
                    raise ArithmeticError("exact comparison failed")
                maximum[k] = max(maximum.get(k, 0), float(delta))
    if not all(0 <= v < 1e-10 for v in maximum.values()):
        raise ArithmeticError("normalization failed")
    print(
        json.dumps(
            {
                "protocol": "F2",
                "eligible": False,
                "abstain": True,
                "publication": False,
                "max_error": max(maximum.values()),
                "errors": maximum,
                "min_control": min(omitted),
                **counts,
            },
            allow_nan=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
