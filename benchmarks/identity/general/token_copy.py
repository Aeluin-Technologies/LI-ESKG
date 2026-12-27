"""F2. Fit Rust sequence laws on preauthorized reports, integrate the F1 order design."""

import json
import math
from itertools import islice

import licorne
import numpy as np
from scipy.special import logsumexp

from . import forest
from .sources import Pair, Population, Row
from .splits import closed_groups

ARMS = ("equality", "overlap", "joint")
BUDGET = {"work": 10**12, "bytes": 536870912}


def project(records: tuple[Row, ...]) -> tuple[list, list[dict]]:
    """Preserve repetitions, empty sequences and absence. Split on U+0020 only."""
    if not 2 <= len(records) <= forest.MAX_ROWS:
        raise ValueError("invalid projection frame")
    fields = []
    stats = [{"absent": 0, "long_tokens": 0, "long_sequences": 0} for _ in range(2)]
    for row in records:
        tokens = []
        for text, summary in zip(row.text, stats, strict=True):
            if text is None:
                summary["absent"] += 1
                tokens.append(None)
                continue
            if (
                not isinstance(text, str)
                or len(text) > 65536
                or any(0xD800 <= ord(c) <= 0xDFFF for c in text)
            ):
                raise ValueError("invalid text support")
            items = list(islice((v for v in text.split(" ") if v), 6))
            summary["long_sequences"] += int(len(items) > 5)
            summary["long_tokens"] += sum(len(v) > 8 for v in items[:5])
            tokens.append([v[:8] for v in items[:5]])
        fields.append(tokens)
    return fields, stats


def request(train: Population, records: tuple[Row, ...]) -> tuple[dict, dict]:
    """Labels can come only from the closed training population."""
    if train.splits or train.universe not in ("all_pairs", "cross_source"):
        raise ValueError("ineligible training")
    training, audit = project(train.records)
    rows, test_audit = project(records)
    design = (
        "All"
        if train.universe == "all_pairs"
        else {"Cross": [r.source for r in train.records]}
    )
    return {
        "training": training,
        "groups": closed_groups(train),
        "design": design,
        "rows": rows,
        **BUDGET,
    }, {"training": audit, "test": test_audit}


def channel(data: dict) -> tuple[np.ndarray, float, dict]:
    """Expand child-major ratios for this small benchmark only."""
    n = len(data["rows"])
    if not 2 <= n <= forest.MAX_ROWS or data["arm"] not in ARMS:
        raise ValueError("invalid channel")
    raw = licorne.general_token_v1(json.dumps(data, allow_nan=False))
    if len(raw.encode()) > 8 * 1024 * 1024:
        raise ValueError("excessive response")
    result = json.loads(raw)
    if (
        result["origin"] != "private_token_v1"
        or result["abstain"] is not True
        or result["publishable"] is not False
        or len(result["ratios"]) != n * (n - 1)
        or not math.isfinite(result["log_root"])
        or result["log_root"] > 0
        or not 1 <= result["linked"] <= 130816
        or not 1 <= result["unlinked"] <= 130816
    ):
        raise ValueError("invalid private channel")
    w = np.zeros((n, n))
    w[~np.eye(n, dtype=bool)] = result["ratios"]
    return (
        w,
        result["log_root"],
        {k: result[k] for k in ("work", "bytes", "linked", "unlinked")},
    )


def ordered(ratios: np.ndarray, order: list[int]) -> np.ndarray:
    """Permute both axes before restricting a child to preceding parents."""
    return np.tril(ratios[np.ix_(order, order)], -1)


def solve(
    ratios: np.ndarray, root: float, design: list[list[int]], queries: list[Pair]
) -> tuple[forest.Tails, dict]:
    """Compute each tail directly, integrating a finite multiset of orders."""
    n = len(ratios)
    if (
        not 2 <= n <= forest.MAX_ROWS
        or ratios.shape != (n, n)
        or not math.isfinite(root)
        or root > 0
        or not 1 <= len(design) <= forest.ORDERS
        or not 1 <= len(queries) <= math.comb(n, 2)
        or any(
            len(order) != n
            or any(type(i) is not int for i in order)
            or sorted(order) != list(range(n))
            for order in design
        )
        or any(
            type(i) is not int or type(j) is not int or not 0 <= i < j < n
            for i, j in queries
        )
        or len(set(queries)) != len(queries)
        or not np.isfinite(ratios).all()
        or np.any(ratios.diagonal() != 0)
        or np.count_nonzero(ratios > 0) != n * (n - 1)
    ):
        raise ValueError("invalid ordered law")
    with np.errstate(all="raise"):
        logs = []
        for order in design:
            w = ordered(ratios, order)
            logs.append(math.fsum(np.log((n + w.sum(axis=1)) / (n + np.arange(n)))))
            del w
        weights = forest.posterior_weights(logs)
        indices = np.asarray(queries).T
        total = np.zeros((2, len(queries)))
        low, high = np.ones(len(queries)), np.zeros(len(queries))
        for order, weight in zip(design, weights, strict=True):
            p, c = forest._conditional(ordered(ratios, order), order, indices)
            term = weight * np.stack((p, c))
            if not np.all(term > 0):
                raise ArithmeticError("lost positive tail")
            total += term
            low = np.minimum(low, p)
            high = np.maximum(high, p)
        forest._check(*total)
        evidence = root + float(logsumexp(logs)) - math.log(len(logs))
        if not math.isfinite(evidence) or evidence > 1e-10:
            raise ArithmeticError("invalid discrete evidence")
    spread = high - low
    return (total[0], total[1]), {
        "orders": len(design),
        "log_evidence": evidence,
        "max_weight": float(weights.max()),
        "effective_orders": 1 / math.fsum(float(w) ** 2 for w in weights),
        "max_range": float(spread.max()),
        "mean_range": float(spread.mean()),
        "over_tenth": int(np.count_nonzero(spread > 0.1)),
    }
