"""Structured evidence using licorne getter types."""

from dataclasses import dataclass
from typing import Protocol


class Observation(Protocol):
    """Minimum immutable view of licorne.Observation. No payload access."""

    @property
    def id(self) -> int: ...

    @property
    def source(self) -> int: ...

    @property
    def content_hash(self) -> bytes: ...


class Context(Protocol):
    """Snapshot getters of licorne.ProviderContext."""

    @property
    def host_snapshot(self) -> int: ...

    @property
    def candidate_snapshot(self) -> int: ...


@dataclass(frozen=True, slots=True, repr=False)
class Scope:
    """Host-issued opaque projection pin and its two LI snapshots."""

    pin: bytes
    host_snapshot: int
    candidate_snapshot: int

    @classmethod
    def capture(cls, pin: bytes, context: Context) -> "Scope":
        """Copy the snapshot numbers without retaining the host callback."""
        return cls(pin, context.host_snapshot, context.candidate_snapshot)


@dataclass(frozen=True, slots=True, repr=False)
class Record:
    """An authorized observation plus its canonical comparison fields."""

    observation: Observation
    name: str | None
    postcode: str | None


@dataclass(frozen=True, slots=True)
class Field:
    """One comparison level conditional on match and nonmatch."""

    m: float
    u: float


@dataclass(frozen=True, slots=True, repr=False)
class Calibration:
    """Host-approved population, extraction and blocking parameters."""

    provider_id: int
    model_version: int
    calibration_id: int
    prior: float
    name: Field
    postcode: Field
    name_frequency_adjustment: bool = False


@dataclass(frozen=True, slots=True, repr=False)
class Reference:
    """Original LI observation coordinates, unique within a projection."""

    id: int
    source: int
    content_hash: bytes


@dataclass(frozen=True, slots=True, repr=False)
class Pair:
    """One Splink prediction with its first admitting rule and log2 odds."""

    left: Reference
    right: Reference
    rule: str
    probability: float
    weight: float


@dataclass(frozen=True, slots=True, repr=False)
class Evidence:
    """Atomic scoped result, including contributors with no candidate."""

    scope: Scope
    model: Calibration
    inputs: tuple[Reference, ...]
    projection_sha256: bytes
    pairs: tuple[Pair, ...]
    engine: str
    profile: str = "li-splink/exact-name-postcode/v1"


class Refused(Exception):
    """Whole-batch rejection. Arguments contain only a stable reason code."""


@dataclass(frozen=True, slots=True, repr=False)
class Training:
    """Private, reauthorizable lineage of a fully labelled projection."""

    scope: Scope
    sha256: bytes
    observations: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class FuzzyCalibration(Calibration):
    """Exclusive exact and near-name masses under both hypotheses."""

    name_near: Field
    population: str
    training: Training | None = None


@dataclass(frozen=True, slots=True, repr=False, kw_only=True)
class BatchEvidence(Evidence):
    """Full projection dependencies and marginal counts in rule order."""

    rule_counts: tuple[int, ...]
    incoming_ids: tuple[int, ...]
