"""I1 private simulation adapter and locked finite-population design."""

import hashlib
import json
from itertools import combinations
from random import Random

import licorne
import numpy as np

from .learning_design import STATES, row
from .methods import PRIORS
from .subset import reference
from .subset_study import BUDGET, SAMPLING

SEED = 20270105
RUNS = 100
ARMS = ("dp", "mep")
DRAWS = 4096
CAP = 131072
WEIGHTS = (0.35, 0.65)
PI = ((0.4, 0.1, 0.1, 0.4), (0.25,) * 4)
ERROR = ((0.05, 0.10), (0.15, 0.20))
ABSENT = (0.10, 0.20)
BAD = (0.05, 0.30)
PRIVATE = {"eligible": False, "publication": False, "abstain": True}


def projection(rows: list[dict]) -> dict:
    """No identity labels, trajectory assignments or true scenarios in the fit."""
    return {
        "classes": [0, 0, 1, 1],
        "states": [
            {"versions": [{"since": 0, "fields": [{"Category": v} for v in state]}]}
            for state in STATES
        ],
        "scenarios": [
            {
                "weight": w,
                "prior": pi,
                "channel_scenario": {
                    "documents": [0.0],
                    "sources": [
                        {"bad": b, "stale": 0.0, "error": e, "absence": ABSENT}
                        for e in ERROR
                    ],
                },
            }
            for w, pi, b in zip(WEIGHTS, PI, BAD, strict=True)
        ],
        "observations": {
            "schema": [
                {
                    "kind": {"Category": {"mass": [0.5, 0.5]}},
                    "mask": {"Mcar": {"absent": a}},
                }
                for a in ABSENT
            ],
            "rows": rows,
        },
    }


def panel(arm: str, rows: list[dict], seed: int) -> dict:
    if arm not in ARMS or not 2 <= len(rows) <= 12:
        raise ValueError("unregistered I1 design")
    prior = (PRIORS[0] | {"theta_ppm": 2000000}) if arm == "dp" else PRIORS[2]
    queries = list(combinations(range(len(rows)), 2))
    first = [r["fields"][0] for r in rows]
    return {
        "projection": projection(rows),
        "selection": {"profile": "custom_partition_model", "prior": prior},
        "queries": queries,
        "guides": [
            (i, j) for i, j in queries if first[i] is not None and first[i] == first[j]
        ],
        "budget": BUDGET | SAMPLING | {"seed": seed},
    }


def design(arm: str, index: int) -> tuple[dict, list[bool], int]:
    """One draw of a whole roster and common scenario under its actual law."""
    if arm not in ARMS or not 0 <= index < RUNS:
        raise ValueError("unregistered population")

    def seed(name: str) -> int:
        domain = f"{SEED}/I1/{arm}/{index}/{name}"
        return int.from_bytes(hashlib.sha256(domain.encode()).digest()[:8], "big")

    rng = Random(seed("population"))
    s = rng.choices(range(2), weights=WEIGHTS, k=1)[0]
    theta = 2 if arm == "dp" else 12
    z = []
    rows = []
    states = {}
    for i in range(12):
        draw = rng.randrange(theta + i)
        if draw < theta:
            label = i
            states[label] = rng.choices(STATES, weights=PI[s], k=1)[0]
        else:
            label = z[draw - theta]
        z.append(label)
        poor = rng.random() < BAD[s]
        fields = []
        for v, e, a in zip(states[label], ERROR[i % 2], ABSENT, strict=True):
            rate = (1 + e) / 2 if poor else e
            observed = rng.randrange(2) if rng.random() < rate else v
            fields.append(None if rng.random() < a else observed)
        rows.append(row(i % 2, *fields))
    data = panel(arm, rows, seed("sampler"))
    return data, [z[i] == z[j] for i, j in data["queries"]], s


def oracle(data: dict) -> dict:
    return reference(
        {k: data[k] for k in ("projection", "selection")}
        | BUDGET
        | {"merge_cost": 2.0, "split_cost": 1.0, "actions": []}
    )


def simulate(data: dict, draws: int = DRAWS) -> tuple[dict, np.ndarray]:
    """Preserve both raw and conditional draws for the same fixed query order."""
    req = (
        {k: data[k] for k in ("projection", "selection", "queries")}
        | BUDGET
        | {"seed": data["budget"]["seed"], "draws": draws, "attempts": CAP}
    )
    out = json.loads(
        licorne.general_independent_v1(
            json.dumps(req, separators=(",", ":"), allow_nan=False)
        )
    )
    n = len(req["projection"]["observations"]["rows"])
    t = len(req["projection"]["scenarios"])
    h = len(req["projection"]["states"])
    q = len(req["queries"])
    work = (
        65536
        + 2048 * t * n * h
        + 32 * CAP * (n * h + t * h + 64 * t)
        + 128 * draws * (t * n * h + n * h + q * h + 64 * n)
    )
    storage = (
        2097152
        + 256 * t * n * h
        + 4096 * t * h
        + 16 * draws * n
        + 128 * draws * (q + 1)
    )
    if (
        not 0 < out["work"] == work <= BUDGET["work"]
        or not 0 < out["bytes"] == storage <= BUDGET["bytes"]
        or out["scenario_count"] != t
        or any(len(w) != n for w in out["worlds"])
        or out["origin"] != "private_independent_v1"
        or out["publishable"] is not False
        or out["abstain"] is not True
        or not draws <= out["attempts"] <= out["generated"] <= CAP
        or out["generated"] - out["attempts"] >= 128
        or out["generated"] % 128
        or not np.isfinite(out["log_bound"])
        or len(out["worlds"]) != draws
        or len(out["scenarios"]) != draws
        or len(out["log_weights"]) != draws
    ):
        raise ValueError("invalid private simulation")
    series = np.asarray(out.pop("tails")).reshape(draws, len(req["queries"]), 2)
    if (
        not np.all((series > 0) & (series <= 1))
        or np.abs(series.sum(axis=2) - 1).max() >= 1e-10
    ):
        raise ValueError("invalid private tails")
    means = series.mean(axis=0)
    out.update(
        masses=[1 / draws] * draws,
        probabilities=means[:, 0],
        complements=means[:, 1],
        max_gap=float(
            np.ptp(
                series.reshape(4, -1, len(req["queries"]), 2).mean(axis=1), axis=0
            ).max()
        ),
    )
    return out, series
