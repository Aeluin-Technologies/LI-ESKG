"""T4 label-free upper bound for a validated private finite trajectory design."""

import math

from .methods import PRIORS
from .truth_oracle import law
from .truth_scale import Projection


def _simplex(masses: list[float], size: int) -> None:
    if (
        len(masses) != size
        or any(type(x) is not float or not 0 < x <= 1 for x in masses)
        or abs(math.fsum(masses) - 1) > 1e-12
    ):
        raise ValueError("invalid ceiling support")


def bound(projection: Projection, selection: dict[str, object]) -> dict[str, float]:
    """Bound a true posterior link under a registered, zero-discount T4 law.

    The caller separately admits the full projection through Rust. This calculation
    ignores observations except for the roster size and never accepts labels.
    """
    prior = selection.get("prior")
    n = len(projection["rows"])
    states = len(projection["states"])
    scenarios = projection["scenarios"]
    if (
        set(selection) != {"profile", "prior"}
        or selection["profile"] != "custom_partition_model"
        or not isinstance(prior, dict)
        or prior not in (PRIORS[0], PRIORS[2])
        or any(type(x) is not int for k, x in prior.items() if k != "family")
        or projection["version"] != "set_trajectory_v1"
        or not 2 <= n <= 4096
        or not 1 <= states <= 64
        or not 1 <= len(scenarios) <= 4
    ):
        raise ValueError("unsupported bound")
    theta = 1.0 if prior == PRIORS[0] else float(n)
    _simplex([s["weight"] for s in scenarios], len(scenarios))
    for s in scenarios:
        _simplex(s["prior"], states)
        if len(s["features"]) > 256 or any(
            not abs(f["log_weight"]) <= 32 for f in s["features"]
        ):
            raise ValueError("unsupported tilt")
    minimum = 1.0
    for model in law(dict(projection, rows=[])):
        masses = model["prior"].tolist()
        _simplex(masses, states)
        minimum = min(minimum, min(masses))
    return {
        "theta": theta,
        "minimum_mass": minimum,
        "link_ceiling": 1 / (1 + theta * minimum),
    }
