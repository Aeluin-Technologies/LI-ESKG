"""Independent pair-by-pair checks on T4 aggregate contingency summaries."""

import json
import math
import unittest
from collections import Counter
from itertools import combinations

from .truth_overlap import summarize

STRATA = (
    "true_long",
    "true_short",
    "false_long_long",
    "false_short_short",
    "false_long_short",
)


def enumerate_pairs(labels: tuple[int, ...], draws: list[list[int]]) -> dict:
    """Slow fixture oracle without a contingency table."""
    sizes = Counter(labels)
    counts = Counter()
    pairs = Counter()
    for i, j in combinations(range(len(labels)), 2):
        a, b = labels[i], labels[j]
        if a == b:
            key = "true_long" if sizes[a] == 320 else "true_short"
        elif sizes[a] != sizes[b]:
            key = "false_long_short"
        else:
            key = "false_long_long" if sizes[a] == 320 else "false_short_short"
        pairs[key] += 1
        counts[key] += sum(w[i] == w[j] for w in draws)
    means = {k: counts[k] / len(draws) for k in STRATA}
    positives = pairs["true_long"] + pairs["true_short"]
    total = math.comb(len(labels), 2)
    tp = means["true_long"] + means["true_short"]
    fp = sum(means[k] for k in STRATA[2:])
    fn = positives - tp
    return {
        **{
            k: {
                "pairs": pairs[k],
                "mean": means[k],
                "rate": means[k] / pairs[k] if pairs[k] else None,
            }
            for k in STRATA
        },
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": total - positives - fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives,
        "binder": (fp + fn) / total,
    }


class TruthOverlap(unittest.TestCase):
    def test_all_strata_interleaved_and_repeated_draws(self) -> None:
        labels = (500, 3) * 320 + (241, 200, 241, 200)
        n = len(labels)
        split = list(range(n))
        joined = [0] * n
        mixed = [i % 5 for i in range(n)]
        perfect = [0, 1] * 320 + [2, 3, 2, 3]
        draws = [split, split, joined, perfect, perfect, perfect, mixed, joined]
        report = summarize(labels, draws)
        self.assertEqual(report["global"], enumerate_pairs(labels, draws))
        for chain, offset in zip(report["chains"], range(0, 8, 2), strict=True):
            self.assertEqual(chain, enumerate_pairs(labels, draws[offset : offset + 2]))
        self.assertIsNone(report["chains"][0]["precision"])
        self.assertEqual(report["chains"][2]["binder"], 0.0)
        json.dumps(report, allow_nan=False)

    def test_precision_is_ratio_of_totals(self) -> None:
        labels = (1, 3, 1, 3)
        joined = [0, 0, 0, 0]
        perfect = [0, 1, 0, 1]
        draws = [joined, perfect] * 2
        report = summarize(labels, draws)
        self.assertEqual(report["global"], enumerate_pairs(labels, draws))
        self.assertEqual(report["global"]["precision"], 0.5)
        self.assertIsNone(report["global"]["false_long_long"]["rate"])
        self.assertIsNone(report["global"]["true_long"]["rate"])

    def test_wide_accumulation_and_registered_sizes(self) -> None:
        for n, long_count, denominators in (
            (504, 1, (51040, 92, 0, 16744, 58880)),
            (864, 1, (51040, 272, 0, 147424, 174080)),
            (4096, 6, (306240, 1088, 1536000, 2365312, 4177920)),
        ):
            labels = tuple(i // 320 for i in range(long_count * 320)) + tuple(
                long_count + i // 2 for i in range(n - long_count * 320)
            )
            with self.assertRaises(ValueError):
                summarize(labels, [[0] * n] * 4)
            with self.assertRaises(ValueError):
                summarize(tuple(i // 2 for i in range(n)), [[0] * n] * 4096)
            # The largest stratum exceeds 2**32 accumulated pairs.
            report = summarize(labels, [[0] * n] * 4096)
            row = report["global"]
            self.assertEqual(tuple(row[k]["pairs"] for k in STRATA), denominators)
            self.assertEqual(row["tp"] + row["fp"], math.comb(n, 2))
            self.assertEqual(row["fn"] + row["tn"], 0.0)
            self.assertEqual(row["recall"], 1.0)
            self.assertEqual(row["false_long_long"]["rate"], 1.0 if n == 4096 else None)
            for chain in report["chains"]:
                self.assertEqual(row, chain)

    def test_row_permutation_preserves_joint_scoring(self) -> None:
        labels = (0, 0, 1, 1, 2, 2, 3, 3)
        worlds = [[0, 1, 1, 0, 0, 0, 1, 2], [0, 0, 0, 1, 2, 2, 3, 1]] * 2
        order = [7, 4, 0, 1, 2, 3, 5, 6]
        moved = []
        for w in worlds:
            seen = {}
            moved.append([seen.setdefault(w[i], len(seen)) for i in order])
        self.assertEqual(
            summarize(labels, worlds), summarize(tuple(labels[i] for i in order), moved)
        )

    def test_reject_invalid_support_order_and_effort(self) -> None:
        row = [0, 0]
        for labels in (
            (),
            (0,),
            (0, 1),
            (0,) * 4,
            (0,) * 4098,
            (-1, -1),
            (2, 2),
            (False, False),
            (1.0, 1.0),
        ):
            with self.assertRaises(ValueError):
                summarize(labels, [row] * 4)
        for draws in (
            [],
            [row] * 5,
            [row] * 4100,
            [row] * 3 + [[1, 0]],
            [row] * 3 + [[0, 2]],
            [row] * 3 + [[0, False]],
            [[0, -1]] * 4,
            [[0]] * 4,
        ):
            with self.assertRaises(ValueError):
                summarize((0, 0), draws)
        for chains in (0, -1, 1, 2, True, 4.0, 8):
            with self.assertRaises(ValueError):
                summarize((0, 0), [row] * 4, chains)
