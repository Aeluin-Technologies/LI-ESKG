"""Audit the fixed observation law and anchor mixture without refitting."""

import json
import math

import numpy as np
from latent import PANEL_NAMES, Study, studies
from stability import B, I


def wedges(n: int, a: I, b: I, truth: I, edges: B) -> int:
    """Count two edges sharing a row, requiring three distinct entities."""
    u = np.r_[a[edges], b[edges]]
    v = np.r_[b[edges], a[edges]]
    degree = np.bincount(u, minlength=n)
    by_entity = np.bincount(n * u + truth[v], minlength=n * n)
    return int((degree @ (degree - 1) - by_entity @ (by_entity - 1)) // 2)


def independent_multiple(masks: I, agreements: list[B]) -> float:
    """Expected count if field agreements permute separately within each mask."""
    total = 0.0
    for pattern in np.unique(masks):
        group = masks == pattern
        none, one = 1.0, 0.0
        for agree in agreements:
            p = float(agree[group].mean())
            one = one * (1 - p) + none * p
            none *= 1 - p
        total += int(group.sum()) * max(0.0, 1 - none - one)
    return total


def audit(case: Study) -> dict[str, object]:
    """Compare observed and model-expected agreements at fixed truth and masks.

    Endpoint sharing induces dependence between pair counts. These numbers
    are descriptive discrepancies without an independent-pair significance test.
    """
    n = len(case.sources)
    a, b = np.triu_indices(n, 1)
    truth = np.array(case.truth)
    same = truth[a] == truth[b]
    source = np.array(case.sources)
    actual = np.zeros(len(a), dtype=int)
    zero = np.ones(len(a))
    one = np.zeros(len(a))
    union = np.zeros(len(a), dtype=bool)
    anchor = np.full((n, n), 0.2 / (n - 1))
    np.fill_diagonal(anchor, 0.0)
    channels = []
    masks = np.zeros(len(a), dtype=np.int64)
    agreements: list[B] = []
    for f in case.fields:
        values = np.array([-1 if v is None else v for v in f.values])
        shared = (values[a] >= 0) & (values[b] >= 0)
        agree = shared & (values[a] == values[b])
        masks = 2 * masks + shared
        agreements.append(agree[~same])
        potential = wedges(n, a, b, truth, shared & ~same)
        observed = wedges(n, a, b, truth, agree & ~same)
        available = int((shared & ~same).sum())
        matches = int((agree & ~same).sum())
        reference = (
            potential * matches * (matches - 1) / (available * (available - 1))
            if available > 1
            else 0.0
        )
        actual += agree
        union |= agree
        copy = 1 - np.array(f.redraw_ppm)[source] / 1e6
        expected = np.where(
            shared, (1 + (f.levels - 1) * same * copy[a] * copy[b]) / f.levels, 0.0
        )
        one = one * (1 - expected) + zero * expected
        zero *= 1 - expected
        channels.append(
            {
                "levels": f.levels,
                "three_entity_wedges": [observed, reference, potential],
                "positive": [
                    int((same & shared).sum()),
                    int((same & agree).sum()),
                    float(expected[same].sum()),
                ],
                "negative": [
                    int((~same & shared).sum()),
                    int((~same & agree).sum()),
                    float(expected[~same].sum()),
                ],
            }
        )
        peer = (values[:, None] == values[None, :]) & (values[:, None] >= 0)
        np.fill_diagonal(peer, False)
        degree = peer.sum(axis=1)
        peer[degree == 0] = True
        np.fill_diagonal(peer, False)
        anchor += (0.8 / len(case.fields)) * peer / peer.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(anchor.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
    joint = (anchor[a, b] + anchor[b, a]) / n
    if np.any(joint < 0.2 / len(a) - 1e-15):
        raise ValueError("hard anchor cut")
    if len(a) != math.comb(n, 2):
        raise ValueError("incomplete population")
    expected_multiple = np.maximum(0.0, 1 - zero - one)
    return {
        "panel": case.panel,
        "pin": case.pin(),
        "positive": int(same.sum()),
        "channels": channels,
        "permuted_nonlinks": independent_multiple(masks[~same], agreements),
        "true_multiple": [
            int(((actual >= 2) & same).sum()),
            float(expected_multiple[same].sum()),
        ],
        "false_multiple": [
            int(((actual >= 2) & ~same).sum()),
            float(expected_multiple[~same].sum()),
        ],
        "missed_by_hard_agreement": int((same & ~union).sum()),
        "pairs": len(a),
        "global_hit": float(same.mean()),
        "mixture_hit": float(joint[same].sum()),
        "min_pair_mass": float(joint.min()),
    }


def check() -> None:
    from latent import Field
    from li_splink.bridge import PartitionSpec

    # In a binary field two separate entities agree with probability 1/2.
    # In three independent fields at least two agreements also have probability 1/2.
    example = Study(
        "fixture",
        [0, 0, 0],
        [Field(2, [0, 0, 1], [500000]) for _ in range(3)],
        PartitionSpec("mep-v1", lambda_ppm=250000, discount_ppm=500000),
        0.25,
        [0, 0, 1],
    )
    record = audit(example)
    assert record["false_multiple"] == [0, 1.0]
    assert record["true_multiple"] == [1, 3 * 0.625**2 - 2 * 0.625**3]
    hit = record["mixture_hit"]
    assert isinstance(hit, float) and math.isclose(hit, 0.6)
    assert record["pairs"] == 3
    a, b = np.triu_indices(4, 1)
    star = a == 0
    assert wedges(4, a, b, np.array([0, 1, 1, 2]), star) == 2
    assert wedges(4, a, b, np.arange(4), star) == 3
    col = np.array([True, True, False, False])
    assert independent_multiple(np.zeros(4, dtype=np.int64), [col, col]) == 1
    assert independent_multiple(np.array([1, 1, 2, 2]), [col, col]) == 2


if __name__ == "__main__":
    check()
    for panel in PANEL_NAMES:
        print(
            json.dumps(audit(studies(panel)), sort_keys=True, allow_nan=False),
            flush=True,
        )
