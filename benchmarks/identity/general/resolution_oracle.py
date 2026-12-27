"""K3 finite report experiments, direct posterior sums and prior sensitivity."""

import json
import math
import sys
import warnings
from collections import Counter
from dataclasses import replace
from itertools import combinations, combinations_with_replacement, product

import numpy as np
from scipy.special import logsumexp

from .key_oracle import blocks, worlds
from .nested_model import Design
from .nested_oracle import cases, direct
from .source_resolution import evaluate

CELLS = ("low_low", "low_high", "high_low", "high_high")
RATES = np.array(list(product((0.25, 0.75), repeat=2)))
FUNCTIONS = np.column_stack((RATES, RATES[:, 0] - RATES[:, 1]))
BASE = np.array([5, 3, 3, 5]) / 16
EXPECTED = {
    "none": ((0, 1, 2, 3),),
    "source_0": ((0, 1), (2, 3)),
    "source_1": ((0, 2), (1, 3)),
    "unordered": ((0,), (1, 2), (3,)),
    "ordered": ((0,), (1,), (2,), (3,)),
}


def validate(errors, key, x, y):
    err = float(np.max(abs(np.asarray(x) - np.asarray(y))))
    if not err < 1e-10:
        raise ArithmeticError("K3 oracle " + key)
    errors[key] = max(errors.get(key, 0.0), err)


def kernel(parent):
    q = np.array([1.0, 3.0, 2.0, 2.0]) / 8
    groups = np.equal.outer(parent, parent)
    mid = groups * q / (groups @ q)[:, None]
    return q, RATES[:, :, None, None] * np.eye(4) + (1 - RATES[:, :, None, None]) * (
        q + mid
    ) / 2


def distribution(n, sources, q, law, errors):
    """Emit every possible report vector, conditional and unconditional on z."""
    outputs = np.asarray(list(product(range(4), repeat=n)))
    rows = [law[:, s][:, :, outputs[:, i]] for i, s in enumerate(sources)]
    answer = np.zeros((4, len(outputs)))
    given = {}
    for z in worlds(n):
        cluster = blocks(z)
        mass = np.ones_like(answer)
        for group in cluster:
            v = math.prod(rows[i] for i in group)
            mass *= np.sum(v * q[None, :, None], axis=1)
        validate(errors, "normalization", mass.sum(axis=1), 1)
        given[z] = mass
        prob = (
            n ** len(cluster)
            * math.prod(math.factorial(len(b) - 1) for b in cluster)
            / math.prod(range(n, 2 * n))
        )
        answer += prob * mass
    validate(errors, "normalization", answer.sum(axis=1), 1)
    return given, answer


def equalities(law, errors):
    out = set()
    for i, j in combinations(range(4), 2):
        delta = float(np.max(abs(law[i] - law[j])))
        if delta < 1e-10:
            validate(errors, "equivalence", law[i], law[j])
            out.add((i, j))
        elif not delta > 1e-7:
            raise ArithmeticError("insufficient separation in finite control")
    return out


def shapes(errors):
    """The joint experiment agrees exactly where both marginal laws agree."""
    checks = Counter()
    for parent in ((0, 0, 0, 0), (0, 1, 2, 3), (0, 0, 1, 1)):
        q, law = kernel(parent)
        validate(errors, "emission", law.sum(axis=3), 1)
        training = []
        prediction = []
        for n in (2, 3, 4):
            for src in product(range(2), repeat=n):
                conditional, total = distribution(n, src, q, law, errors)
                training.extend(
                    (src, z, equalities(matrix, errors))
                    for z, matrix in conditional.items()
                )
                prediction.append((src, equalities(total, errors)))
        for (t, z, left), (u, right) in product(training, prediction):
            d = Design(
                [0] * len(t),
                list(z),
                list(t),
                [0] * len(u),
                list(u),
                [0],
                [q[0].item()],
                [q[np.asarray(parent) == 0].sum().item()],
            )
            observed = d.solve("low_high", inspect_rates=True).audit["resolution"]
            for status, expected in zip(
                observed, (left, right, left & right), strict=True
            ):
                if {
                    pair
                    for block in EXPECTED[status]
                    for pair in combinations(block, 2)
                } != expected:
                    raise ArithmeticError("incorrect distinguishability")
            checks[observed[0]] += 1
    return dict(checks)


def allocations(resolution):
    # Split each class mass equally between any two members with replacement.
    groups = EXPECTED[resolution]
    for choices in product(*(combinations_with_replacement(g, 2) for g in groups)):
        prior = np.zeros(4)
        for (i, j), g in zip(choices, groups, strict=True):
            mass = sum(BASE[k] for k in g)
            prior[i] += mass / 2
            prior[j] += mass / 2
        yield prior


def reference(tails, evidence, prior):
    indices = np.flatnonzero(prior)
    values = np.log(prior[indices]) + evidence[indices]
    logs = values - logsumexp(values)
    pairs = logsumexp(tails[indices] + logs[:, None, None], axis=0)
    return logs, np.exp(logs) @ FUNCTIONS[indices], pairs


def relabel(d, queries):
    """Reverse both rosters and rebuild every first-occurrence dictionary."""
    fine, parents, labels = {}, {}, {}
    training = [fine.setdefault(i, len(fine)) for i in d.training[::-1]]
    observed = [fine.setdefault(i, len(fine)) for i in d.observed[::-1]]
    mapping = [parents.setdefault(d.parent[i], len(parents)) for i in fine]
    renamed = Design(
        training,
        [labels.setdefault(k, len(labels)) for k in d.labels[::-1]],
        d.train_sources[::-1],
        observed,
        d.sources[::-1],
        mapping,
        [d.fine[i] for i in fine],
        [d.coarse[j] for j in parents],
    )
    last = len(observed) - 1
    return evaluate(renamed, [(last - j, last - i) for i, j in queries])


def compare_renamed(errors, base, other, swap):
    tag = "reversal" if swap else "relabelling"
    names = {"source_0": "source_1", "source_1": "source_0"} if swap else {}
    if [names.get(k, k) for k in base[3]["resolution"]] != other[3]["resolution"]:
        raise ArithmeticError("design changed")
    for a, b in zip(base[:2], other[:2], strict=True):
        validate(
            errors,
            tag,
            a.baseline.logs,
            b.baseline.logs[[0, 2, 1, 3]] if swap else b.baseline.logs,
        )
        for x, y in (
            (a.baseline.tails, b.baseline.tails),
            (a.lower, b.lower),
            (a.upper, b.upper),
        ):
            validate(errors, tag, np.log(x), np.log(y))
        means = b.baseline.means.copy()
        bounds = np.array(b.audit["bounds"])
        if swap:
            means = means[[1, 0, 2]]
            means[2] *= -1
            bounds = bounds[:, [1, 0, 2]]
            bounds[:, 2] = -bounds[::-1, 2]
        validate(errors, tag, a.baseline.means, means)
        validate(errors, tag, a.audit["bounds"], bounds)


def compare(d, errors):
    queries, ref, norm, count = direct(d)
    validate(errors, "normalization", norm, 0)
    original = evaluate(d, queries)
    cut, joint, _, audit = original
    t, u, tails = (np.asarray([ref[k][i] for k in CELLS]) for i in range(3))
    validate(errors, "odds", audit["log_odds"], [x[2] - x[1] for x in (t, u, t + u)])
    for item, evidence in ((cut, t), (joint, t + u)):
        logs, means, lp = reference(tails, evidence, BASE)
        validate(errors, "weights", item.baseline.logs, logs)
        validate(errors, "means", item.baseline.means, means)
        validate(errors, "log_tails", np.log(item.baseline.tails), lp)
        validate(errors, "tails", item.baseline.tails, np.exp(lp))
        grid = [
            reference(tails, evidence, p) for p in allocations(audit["resolution"][0])
        ]
        for j, (op, limit) in enumerate(((np.min, item.lower), (np.max, item.upper))):
            validate(
                errors,
                "rate_bounds",
                item.audit["bounds"][j],
                op([x[1] for x in grid], axis=0),
            )
            validate(
                errors, "tail_bounds", np.log(limit), op([x[2] for x in grid], axis=0)
            )
    flip = replace(
        d,
        train_sources=[1 - s for s in d.train_sources],
        sources=[1 - s for s in d.sources],
    )
    compare_renamed(errors, original, evaluate(flip, queries), True)
    compare_renamed(errors, original, relabel(d, queries), False)
    return count


def run():
    errors = {}
    counts = shapes(errors)
    saturated = checked = partitions = 0
    for d in cases():
        if d.fine == [1.0]:
            d.solve("high_low")
            try:
                d.solve("high_low", inspect_rates=True)
            except ValueError:
                saturated += 1
                continue
            raise ArithmeticError("unconfirmed support accepted")
        partitions += compare(d, errors)
        checked += 1
    if (checked, saturated) != (13, 1) or sum(counts.values()) != 24192:
        raise ArithmeticError("lost cases")
    for labels, sources in (([0, 1], [0, 1]), ([0, 0], [0, 1]), ([0, 0], [0, 0])):
        d = Design(
            [0, 1],
            labels,
            sources,
            [1, 0, 2],
            [0, 1, 0],
            [0, 0, 1],
            [0.2, 0.15, 0.25],
            [0.5, 0.4],
        )
        partitions += compare(d, errors)
    return {
        "protocol": "K3",
        "designs": counts,
        "comparisons": checked + 3,
        "saturated": saturated,
        "partitions": partitions,
        "errors": errors,
        "eligible": False,
        "publication": False,
        "abstain": True,
    }


def output(build):
    sys.excepthook = lambda kind, *_: print(
        "private K3 failure", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _m, kind, *args, **kwargs: print(
        "K3 warning", kind.__name__, file=sys.stderr
    )
    record = json.dumps(build(), allow_nan=False)
    if len(record) > 262144:
        raise ValueError("excessive aggregate")
    print(record)


if __name__ == "__main__":
    output(run)
