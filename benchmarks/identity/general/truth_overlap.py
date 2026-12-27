"""T4 scoring of complete retained partitions against hidden simulation labels.

Only aggregate counts leave the scorer. Report-level truth never enters
preparation, calibration, guide construction or inference.
"""

from __future__ import annotations

from collections import Counter
from math import comb
from typing import TypedDict

STRATA = (
    "true_long",
    "true_short",
    "false_long_long",
    "false_short_short",
    "false_long_short",
)
REGISTERED = {504: (1, 92), 864: (1, 272), 4096: (6, 1088)}
type Counts = tuple[int, int, int, int, int]


class Stratum(TypedDict):
    """Fixed pair population and empirical coassignment."""

    pairs: int
    mean: float
    rate: float | None


class Summary(TypedDict):
    """Mean confusion counts per draw and ratios of these means."""

    true_long: Stratum
    true_short: Stratum
    false_long_long: Stratum
    false_short_short: Stratum
    false_long_short: Stratum
    tp: float
    fp: float
    fn: float
    tn: float
    precision: float | None
    recall: float | None
    binder: float


Comparison = TypedDict("Comparison", {"global": Summary, "chains": list[Summary]})


def _roster(labels: tuple[int, ...]) -> tuple[Counts, list[bool]]:
    n = len(labels)
    if not 2 <= n <= 4096 or any(type(x) is not int or not 0 <= x < n for x in labels):
        raise ValueError("invalid entity ordinals")
    populations = Counter(labels)
    counts = Counter(populations.values())
    long_count, short_count = counts[320], counts[2]
    if 320 * long_count + 2 * short_count != n or (
        n in REGISTERED and REGISTERED[n] != (long_count, short_count)
    ):
        raise ValueError("invalid simulation multiplicities")
    pairs = (
        long_count * comb(320, 2),
        short_count,
        320**2 * comb(long_count, 2),
        4 * comb(short_count, 2),
        640 * long_count * short_count,
    )
    if sum(pairs) != comb(n, 2):
        raise ArithmeticError("pair populations do not reconcile")
    return pairs, [populations[x] == 320 for x in labels]


def _draw(labels: tuple[int, ...], is_long: list[bool], world: list[int]) -> Counts:
    """Add each coassigned pair exactly once at its later endpoint."""
    n = len(labels)
    occupied: dict[int, int] = {}
    long = [0] * n
    short = [0] * n
    true_long = true_short = false_long = false_short = cross = 0
    next_block = 0
    for entity, large, block in zip(labels, is_long, world, strict=True):
        if type(block) is not int or not 0 <= block <= next_block:
            raise ValueError("noncanonical retained partition")
        if block == next_block:
            next_block += 1
        # The integer key encodes one occupied contingency cell. Its
        # value is the number of earlier reports in that cell.
        key = entity * n + block
        same = occupied.get(key, 0)
        occupied[key] = same + 1
        if large:
            true_long += same
            false_long += long[block] - same
            cross += short[block]
            long[block] += 1
        else:
            true_short += same
            false_short += short[block] - same
            cross += long[block]
            short[block] += 1
    counts = (true_long, true_short, false_long, false_short, cross)
    if sum(counts) != sum(comb(long[b] + short[b], 2) for b in range(next_block)):
        raise ArithmeticError("inconsistent occupied cells")
    return counts


def _summary(pairs: Counts, counts: list[int], draws: int) -> Summary:
    def stratum(i: int) -> Stratum:
        total = pairs[i]
        return {
            "pairs": total,
            "mean": counts[i] / draws,
            "rate": counts[i] / (total * draws) if total else None,
        }

    # Keep arbitrary-precision integer totals until the final division.
    tp = sum(counts[:2])
    fp = sum(counts[2:])
    actual = sum(pairs[:2]) * draws
    all_pairs = sum(pairs) * draws
    fn = actual - tp
    tn = all_pairs - actual - fp
    if (
        min(tp, fp, fn, tn) < 0
        or tp + fp + fn + tn != all_pairs
        or any(
            not 0 <= x <= draws * limit for x, limit in zip(counts, pairs, strict=True)
        )
    ):
        raise ArithmeticError("inconsistent retained totals")
    return {
        "true_long": stratum(0),
        "true_short": stratum(1),
        "false_long_long": stratum(2),
        "false_short_short": stratum(3),
        "false_long_short": stratum(4),
        "tp": tp / draws,
        "fp": fp / draws,
        "fn": fn / draws,
        "tn": tn / draws,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / actual if actual else None,
        "binder": (fp + fn) / all_pairs,
    }


def summarize(
    labels: tuple[int, ...], worlds: list[list[int]], chains: int = 4
) -> Comparison:
    """Score four contiguous chains of equally weighted canonical worlds.

    Registered T1 rosters require all 4,096 draws. Smaller fixtures can
    shorten each chain, retaining the same stratum semantics. The caller
    verifies equal posterior weights and the chain schedule before use.
    The expected time is linear in total retained labels. Live auxiliary
    memory is linear in roster size. Repeated draws remain distinct.
    """
    if (
        type(labels) is not tuple
        or type(worlds) is not list
        or type(chains) is not int
        or chains != 4
    ):
        raise ValueError("invalid chain input")
    n = len(labels)
    if (
        not chains <= len(worlds) <= 4096
        or len(worlds) % chains
        or (n in REGISTERED and len(worlds) != 4096)
        or any(type(w) is not list or len(w) != n for w in worlds)
    ):
        raise ValueError("invalid chain boundaries")
    pairs, is_long = _roster(labels)
    length = len(worlds) // chains
    per_chain = [[0] * len(STRATA) for _ in range(chains)]
    pooled = [0] * len(STRATA)
    for index, world in enumerate(worlds):
        totals = per_chain[index // length]
        for k, value in enumerate(_draw(labels, is_long, world)):
            if not 0 <= value <= pairs[k]:
                raise ArithmeticError("invalid stratum count")
            totals[k] += value
            pooled[k] += value
    if pooled != [sum(items) for items in zip(*per_chain, strict=True)]:
        raise ArithmeticError("chain totals do not reconcile")
    return {
        "global": _summary(pairs, pooled, len(worlds)),
        "chains": [_summary(pairs, totals, length) for totals in per_chain],
    }
