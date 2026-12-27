"""Protocol M1 exact worlds. Analytic v1 and typed Rust v2 share M-EP(1,0)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import lgamma, log

import licorne
import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

from .simulation import Population, Projection, v1

type Tails = tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class Design:
    """Canonical assignments, subset masks and the exact fixed-n prior."""

    worlds: NDArray[np.int64]
    pairs: tuple[tuple[int, int], ...]
    shared: NDArray[np.bool_]
    members: NDArray[np.bool_]
    masks: NDArray[np.int64]
    prior: NDArray[np.float64]


@lru_cache(maxsize=2)
def design(n: int) -> Design:
    """Enumerate all restricted growth strings, once per design."""
    if n not in (6, 8):
        raise ValueError("unregistered M1 roster")
    worlds = [(0,)]
    for _ in range(1, n):
        worlds = [w + (j,) for w in worlds for j in range(max(w) + 2)]
    labels = np.array(worlds, dtype=np.int64)
    pairs = tuple(combinations(range(n), 2))
    i, j = np.array(pairs).T
    shared = labels[:, i] == labels[:, j]
    bits = 1 << np.arange(n)
    members = np.bitwise_and(np.arange(1 << n)[:, None], bits) > 0
    masks = np.stack([((labels == k) * bits).sum(axis=1) for k in range(n)], axis=1)
    # EPL discount zero, theta = n. The global normalization cancels.
    block = np.array(
        [log(n) + lgamma(mask.bit_count()) if mask else 0.0 for mask in range(1 << n)]
    )
    prior = block[masks].sum(axis=1)
    for array in (labels, shared, members, masks, prior):
        array.setflags(write=False)
    return Design(labels, pairs, shared, members, masks, prior)


def _tails(frame: Design, weights: NDArray[np.float64]) -> Tails:
    if (
        weights.shape != (len(frame.worlds),)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or abs(float(weights.sum()) - 1.0) >= 1e-10
    ):
        raise ValueError("invalid exact support")
    yes = np.einsum("i,ij->j", weights, frame.shared)
    no = np.einsum("i,ij->j", weights, ~frame.shared)
    if np.any(yes <= 0) or np.any(no <= 0):
        raise ValueError("unrepresentable positive mass")
    return yes / (yes + no), no / (yes + no)


def baseline(pop: Population) -> Tails:
    """Integrate one independent uniform truth per field and block for v1."""
    n = len(pop.rows)
    frame = design(n)
    input_v1 = v1(pop)
    block = np.zeros(1 << n)
    for field in input_v1["fields"]:
        levels = field["levels"]
        # Missing reports contribute log(1) at every truth level.
        measured = np.zeros((n, levels))
        for i, (s, x) in enumerate(
            zip(input_v1["sources"], field["values"], strict=True)
        ):
            if x is not None:
                e = field["redraw_ppm"][s] / 1e6
                measured[i, :] = log(e / levels)
                measured[i, x] = log(1 - e + e / levels)
        terms = np.einsum("ij,jk->ik", frame.members, measured)
        block += logsumexp(terms, axis=1) - log(levels)
    block[0] = 0.0
    weights = frame.prior + block[frame.masks].sum(axis=1)
    return _tails(frame, np.exp(weights - logsumexp(weights)))


def solve(data: Projection, n: int) -> Tails:
    """Return both unrestricted tails of the original M1 law."""
    return enumerated(data, n)[0]


def enumerated(data: Projection, n: int) -> tuple[Tails, NDArray[np.float64]]:
    """Reject missing worlds or discrepancies with direct weighted events."""
    frame = design(n)
    request = {
        "selection": {
            "profile": "custom_partition_model",
            "prior": {"family": "mep-v1", "lambda_ppm": 1000000, "discount_ppm": 0},
        },
        "projection": data,
        "method": "exact",
        "queries": frame.pairs,
        "guides": [],
        "budget": {
            "chains": 4,
            "burn": 512,
            "draws": 1024,
            "seed": 20261227,
            "work": 100_000_000_000,
            "bytes": 536870912,
        },
    }
    result = json.loads(
        licorne.general_infer(
            json.dumps(request, separators=(",", ":"), allow_nan=False)
        )
    )
    if (
        result["origin"] != "typed_research"
        or result["publishable"]
        or result["scenarios"]
        or not np.array_equal(frame.worlds, result["worlds"])
    ):
        raise ValueError("unsupported enumeration")
    masses = np.asarray(result["masses"], dtype=float)
    tails = _tails(frame, masses)
    for calculated, reported in zip(
        tails, (result["probabilities"], result["complements"]), strict=True
    ):
        if np.shape(reported) != calculated.shape or not np.all(
            np.abs(calculated - reported) < 1e-10
        ):
            raise ValueError("inconsistent exact tails")
    return tails, masses


def binder(tails: Tails, n: int) -> tuple[list[int] | None, float]:
    """Minimize symmetric pair loss over all partitions and abstain on ties."""
    frame = design(n)
    p, q = tails
    loss = np.where(frame.shared, q, p).mean(axis=1)
    minimum = float(loss.min())
    best = np.flatnonzero(loss <= minimum + 1e-12)
    return (frame.worlds[best[0]].tolist() if len(best) == 1 else None), minimum
