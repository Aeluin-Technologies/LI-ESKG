"""Private typed adapter shared by the X3 controls and studies."""

import json

import licorne
import numpy as np


def integrate(data: dict, draws: list, queries: list) -> np.ndarray:
    """Check private status, orientation and normal positive masses."""
    request = {
        "projection": data["projection"],
        "selection": data["selection"],
        "draws": draws,
        "queries": queries,
        "work": 10**12,
        "bytes": 536870912,
    }
    wire = licorne.general_pair_condition_v1(
        json.dumps(request, allow_nan=False, separators=(",", ":"))
    )
    if len(wire.encode()) > 32 * 1024**2:
        raise ValueError("unavailable series")
    result = json.loads(wire)
    if (
        result["origin"] != "private_pair_condition_v1"
        or result["publishable"] is not False
        or result["abstain"] is not True
        or any(not 0 < result[k] <= request[k] for k in ("bytes", "work"))
    ):
        raise ValueError("unexpected series authority")
    tails = np.asarray(result["tails"], dtype=float)
    if (
        tails.shape != (len(draws) * len(queries), 2)
        or not np.all((tails >= np.finfo(float).tiny) & (tails <= 1))
        or np.max(np.abs(tails.sum(axis=1) - 1)) >= 1e-10
    ):
        raise ValueError("invalid private tails")
    return tails.reshape(len(draws), len(queries), 2)
