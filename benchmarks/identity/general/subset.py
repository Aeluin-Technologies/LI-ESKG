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
