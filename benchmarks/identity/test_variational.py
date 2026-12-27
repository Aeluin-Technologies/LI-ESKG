"""Independent finite posterior for a six-row source-conditioned M-EP study."""

import json
import math
import unittest
from collections.abc import Iterator
from itertools import combinations
from unittest.mock import patch

import numpy as np
from latent import Field, Study
from li_splink.bridge import PartitionSpec
from scipy.special import logsumexp
from variational import compare, solve


def worlds(w: tuple[int, ...], n: int) -> Iterator[tuple[int, ...]]:
    if len(w) == n:
        yield w
        return
    for z in range(max(w) + 2):
        yield from worlds((*w, z), n)


def exact(case: Study, w: tuple[int, ...]) -> float:
    """Sequential prior with theta fixed at n/4. Sum every latent value."""
    prior = 1.0
    counts: list[int] = []
    for i, z in enumerate(w):
        theta = len(w) / 4
        if z == len(counts):
            prior *= (theta + 0.5 * len(counts)) / (theta + i)
            counts.append(0)
        else:
            prior *= (counts[z] - 0.5) / (theta + i)
        counts[z] += 1
    for z in set(w):
        for f in case.fields:
            emission = 0.0
            for latent in range(f.levels):
                score = 1 / f.levels
                for i, label in enumerate(w):
                    if z != label or f.values[i] is None:
                        continue
                    noise = f.redraw_ppm[case.sources[i]] / 1e6
                    score *= noise / f.levels + (1 - noise) * (f.values[i] == latent)
                emission += score
            prior *= emission
    return math.log(prior)


class EvidenceBound(unittest.TestCase):
    def test_exact_evidence_dominates_both_bounds(self) -> None:
        case = Study(
            "oracle",
            [0, 1] * 3,
            [
                Field(4, [0, 0, 1, 1, 2, None], [160000, 200000]),
                Field(3, [0, 0, 0, 2, 2, 2], [80000, 320000]),
            ],
            PartitionSpec("mep-v1", lambda_ppm=250000, discount_ppm=500000),
            0.2,
            [0, 0, 1, 2, 3, 3],
        )
        space = list(worlds((0,), 6))
        self.assertEqual(len(space), 203)
        scores = np.array([exact(case, w) for w in space])
        log_z = logsumexp(scores)
        p = np.exp(scores - log_z) @ np.asarray(
            [[w[i] == w[j] for i, j in combinations(range(6), 2)] for w in space]
        )
        for batch in (False, True):
            for k in (6, 12):
                fit = solve(case, k, batch)
                self.assertGreaterEqual(log_z + 1e-10, max(fit.bound))
                self.assertTrue(np.all((fit.p > 0) & (fit.p < 1)))
                if not batch:
                    self.assertGreaterEqual(float(np.min(np.diff(fit.bound))), -1e-8)
                print(
                    "ORACLE "
                    + json.dumps(
                        {
                            "svi": batch,
                            "sticks": k,
                            "exact_log_evidence": float(log_z),
                            "kl": float(log_z - fit.bound[-1]),
                            "pair_mae": float(np.abs(p - fit.p).mean()),
                            "pair_max": float(np.abs(p - fit.p).max()),
                        },
                        allow_nan=False,
                    ),
                    flush=True,
                )

    def test_bootstrap_has_no_empty_entities(self) -> None:
        case = Study(
            "sparse",
            [0] * 4,
            [Field(4, [0, 0, 1, 1], [200000])],
            PartitionSpec("mep-v1", lambda_ppm=250000, discount_ppm=500000),
            0.25,
            [0, 0, 2, 2],
        )
        with (
            patch("variational.report", return_value={}) as score,
            patch("builtins.print"),
        ):
            compare(case)
        self.assertEqual(score.call_count, 4)
        for call in score.call_args_list:
            np.testing.assert_array_equal(call.args[2], [0, 0, 1, 1])

    def test_reject_ordinary_prior(self) -> None:
        case = Study(
            "invalid",
            [0, 0],
            [Field(5, [0, 1], [500000])],
            PartitionSpec(
                "ep-v1", profile="general_clustering", theta_ppm=1000000, discount_ppm=0
            ),
            0.5,
            [0, 1],
        )
        with self.assertRaises(ValueError):
            solve(case, 2, False)
