"""Prespecified measurement and review designs for the private U1 experiment."""

import json
from itertools import combinations, product

import licorne

from .methods import PRIORS

STATES = tuple(product(range(2), repeat=2))
ERROR = ((0.05, 0.1), (0.20, 0.25))
ABSENT = (0.05, 0.1)
GRID = ((0.55, 0.05), (0.55, 0.45), (0.9, 0.05), (0.9, 0.45))
WEIGHTS = (0.15, 0.25, 0.25, 0.35)
BUDGET = {
    "chains": 4,
    "burn": 1,
    "draws": 2,
    "seed": 20261231,
    "work": 10**11,
    "bytes": 536870912,
}


def row(source: int, x: int | None, y: int | None) -> dict:
    """Encode observed categories only."""
    return {
        "source": source,
        "document": 0,
        "time": 0,
        "fields": [None if v is None else {"Category": v} for v in (x, y)],
    }


def scenario(q: float, b: float, weight: float) -> dict:
    """One common alternative determines both entity and source laws."""
    return {
        "weight": weight,
        "prior": [(q if x == y else 1 - q) / 2 for x, y in STATES],
        "channel_scenario": {
            "documents": [0.0],
            "sources": [
                {"bad": b, "stale": 0.0, "error": g, "absence": ABSENT} for g in ERROR
            ],
        },
    }


def projection(rows: list[dict]) -> dict:
    """Same ordered scenarios across the training and prediction experiments."""
    return {
        "classes": [0, 0, 1, 1],
        "states": [
            {"versions": [{"since": 0, "fields": [{"Category": v} for v in xy]}]}
            for xy in STATES
        ],
        "scenarios": [
            scenario(q, b, w) for (q, b), w in zip(GRID, WEIGHTS, strict=True)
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


def review(i: int, j: int, linked: bool, *, weak: bool = False) -> dict:
    """Report one observed answer with fixed operating characteristics."""
    return {
        "left": i,
        "right": j,
        "positive": linked,
        "sensitivity_ppm": 850000 if weak else 1000000,
        "false_positive_ppm": 150000 if weak else 0,
    }


def request(
    train: list[dict], panels: list[dict], forecast: list[dict], prior: dict = PRIORS[2]
) -> dict:
    """No forecast labels or second model on this route."""
    return {
        "projection": projection(train),
        "panels": panels,
        "forecast": forecast,
        "selection": {"profile": "custom_partition_model", "prior": prior},
        "queries": list(combinations(range(len(forecast)), 2)),
        "budget": BUDGET.copy(),
    }


def predict(data: dict) -> dict:
    """Check that the result has no transferable authority."""
    result = json.loads(licorne.general_learn_v1(json.dumps(data, allow_nan=False)))
    if result["origin"] != "private_learning_v1" or result["publishable"] is not False:
        raise ValueError("unexpected learning output")
    return result
