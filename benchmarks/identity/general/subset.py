"""Typed private interface shared between the X1 oracle and study."""

import json

import licorne

LOSSES = ("Binder", "asymmetric", "VI")


def reference(data: dict) -> dict:
    """Check that the reference remains a private statistic."""
    result = json.loads(licorne.general_subset_v1(json.dumps(data, allow_nan=False)))
    if result["origin"] != "private_subset_v1" or result["publishable"] is not False:
        raise ValueError("unexpected authority")
    return result


def minimize(draws: list[list[int]], merge: float = 2.0, split: float = 1.0) -> dict:
    """Keep empirical optima private. Tied actions must have no labels."""
    data = {
        "draws": draws,
        "merge_cost": merge,
        "split_cost": split,
        "work": 10**12,
        "bytes": 536870912,
    }
    wire = licorne.general_sample_risk_v1(json.dumps(data, allow_nan=False))
    result = json.loads(wire)
    if (
        len(wire.encode()) > 16384
        or result["origin"] != "private_sample_risk_v1"
        or result["publishable"] is not False
        or result["abstain"] is not True
    ):
        raise ValueError("unexpected empirical authority")
    for a, b, labels in zip(
        result["minimum"], result["runner_up"], result["labels"], strict=True
    ):
        if not (0 <= a <= b < float("inf")) or ((b - a <= 1e-12) != (labels is None)):
            raise ValueError("invalid empirical gap")
    return result
