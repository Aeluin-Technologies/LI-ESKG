"""Scoped structured pair predictions for LI-ESKG."""

from .adapter import predict
from .contracts import (
    Calibration,
    Evidence,
    Field,
    Pair,
    Record,
    Reference,
    Refused,
    Scope,
)

__all__ = [
    "Calibration",
    "Evidence",
    "Field",
    "Pair",
    "Record",
    "Reference",
    "Refused",
    "Scope",
    "predict",
]
