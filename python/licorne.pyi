from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from os import PathLike
from typing import Protocol

class QueueFullError(Exception): ...
class ResolverClosedError(Exception): ...
class ResolutionError(Exception): ...

class GeoPoint:
    def __init__(
        self,
        latitude: float,
        longitude: float,
        altitude_meters: float | None = None,
    ) -> None: ...
    @property
    def latitude(self) -> float: ...
    @property
    def longitude(self) -> float: ...
    @property
    def altitude_meters(self) -> float | None: ...
    def distance_to(self, other: GeoPoint) -> float: ...

class SpatialComponent:
    def __init__(self, point: GeoPoint, accuracy_meters: float) -> None: ...
    @property
    def point(self) -> GeoPoint: ...
    @property
    def accuracy_meters(self) -> float: ...
    def log_likelihood(self, other: SpatialComponent) -> float: ...

class Covariance2D:
    def __init__(self, xx: float, xy: float, yy: float) -> None: ...
    @property
    def xx(self) -> float: ...
    @property
    def xy(self) -> float: ...
    @property
    def yy(self) -> float: ...

class SpatialGaussian2D:
    def __init__(
        self,
        mean_x_meters: float,
        mean_y_meters: float,
        covariance: Covariance2D,
    ) -> None: ...
    @property
    def mean_meters(self) -> tuple[float, float]: ...
    @property
    def covariance(self) -> Covariance2D: ...
    def log_likelihood(self, other: SpatialGaussian2D) -> float: ...

class Observation:
    def __init__(
        self,
        id: int,
        source: int,
        modality: int,
        event_time_micros: int,
        payload: bytes,
        *,
        ingestion_time_micros: int | None = None,
        content_hash: bytes | None = None,
        supersedes: int | None = None,
        quality_schema: int = 0,
        quality_payload: bytes = b"",
    ) -> None: ...
    @property
    def id(self) -> int: ...
    @property
    def source(self) -> int: ...
    @property
    def modality(self) -> int: ...
    @property
    def event_time_micros(self) -> int: ...
    @property
    def ingestion_time_micros(self) -> int: ...
    @property
    def supersedes(self) -> int | None: ...
    @property
    def content_hash(self) -> bytes: ...
    @property
    def payload(self) -> bytes | None: ...
    @property
    def quality_schema(self) -> int | None: ...
    @property
    def quality_payload(self) -> bytes | None: ...

class ScoreContribution:
    def __init__(
        self,
        value: float,
        semantics: str,
        provider_id: int,
        model_version: int,
        calibration_id: int,
        validity_domain: str,
    ) -> None: ...
    @property
    def value(self) -> float: ...
    @property
    def semantics(self) -> str: ...
    @property
    def provider_id(self) -> int: ...
    @property
    def model_version(self) -> int: ...
    @property
    def calibration_id(self) -> int: ...
    @property
    def validity_domain(self) -> str: ...

class Candidate:
    @staticmethod
    def latent(identity_id: int) -> Candidate: ...
    @staticmethod
    def known(backend: int, key: str, snapshot: int) -> Candidate: ...
    @property
    def kind(self) -> str: ...
    @property
    def identity_id(self) -> int | None: ...
    @property
    def backend(self) -> int | None: ...
    @property
    def key(self) -> str | None: ...
    @property
    def snapshot(self) -> int | None: ...

class ProviderContext:
    @property
    def host_snapshot(self) -> int: ...
    @property
    def candidate_snapshot(self) -> int: ...

class FactorTable:
    def __init__(
        self,
        variables: Sequence[int],
        cardinalities: Sequence[int],
        log_potentials: Sequence[float],
        *,
        contributions: Sequence[ScoreContribution] | None = None,
    ) -> None: ...
    @property
    def variables(self) -> list[int]: ...
    @property
    def cardinalities(self) -> list[int]: ...
    @property
    def log_potentials(self) -> list[float]: ...
    @property
    def contributions(self) -> list[ScoreContribution]: ...

class AnalysisProvider(Protocol):
    provider_id: int
    schema_id: int
    model_version: int
    calibration_id: int
    def generate_candidates(
        self, observations: list[Observation], context: ProviderContext
    ) -> Sequence[Sequence[int | Candidate]]: ...
    def emit_factors(
        self,
        observations: list[Observation],
        candidates: list[list[Candidate]],
        context: ProviderContext,
    ) -> Sequence[FactorTable]: ...

class Distribution:
    @property
    def entries(self) -> list[tuple[str, float]]: ...
    def probability(self, label: str) -> float | None: ...

class SolverResult:
    @property
    def distributions(self) -> list[Distribution]: ...
    @property
    def iterations(self) -> int: ...
    @property
    def residual(self) -> float: ...
    @property
    def stopping_reason(self) -> str: ...
    @property
    def exact(self) -> bool: ...

class SumProductSolver:
    def __init__(
        self,
        solver_version: int = 1,
        max_iterations: int = 20,
        tolerance: float = 1e-9,
        damping: float = 0.0,
        candidate_log_prior: float = 0.0,
        new_log_prior: float = 0.0,
        noise_log_prior: float = -4.0,
        boundary_treatment: str = "global",
    ) -> None: ...
    def solve(
        self,
        candidates: Sequence[Sequence[int]],
        factors: Sequence[FactorTable],
    ) -> SolverResult: ...

class H3CandidateIndex:
    def __init__(self, resolution: int = 9, ring_size: int = 1) -> None: ...
    def register(
        self, identity_id: int, point: GeoPoint, accuracy_meters: float = 0.0
    ) -> int: ...
    def remove(self, identity_id: int) -> bool: ...
    def query(
        self, point: GeoPoint, accuracy_meters: float = 0.0
    ) -> list[int]: ...
    def get(self, identity_id: int) -> SpatialComponent | None: ...
    def cell(self, point: GeoPoint) -> int: ...
    def __len__(self) -> int: ...

class Resolution:
    @property
    def observation_id(self) -> int: ...
    @property
    def decision_id(self) -> int: ...
    @property
    def inference_id(self) -> int: ...
    @property
    def action(self) -> str: ...
    @property
    def identity_id(self) -> int | None: ...
    @property
    def host_reference(self) -> tuple[int, str, int] | None: ...
    @property
    def created_identity(self) -> bool: ...
    @property
    def probabilities(self) -> list[tuple[str, float]]: ...
    @property
    def iterations(self) -> int: ...
    @property
    def residual(self) -> float: ...
    @property
    def exact(self) -> bool: ...

class BatchResult:
    @property
    def tenant_id(self) -> str: ...
    @property
    def tickets(self) -> list[int]: ...
    @property
    def resolutions(self) -> list[Resolution]: ...
    @property
    def evidence_commit(self) -> int | None: ...
    @property
    def resolution_commit(self) -> int | None: ...
    @property
    def final_version(self) -> int | None: ...
    @property
    def error(self) -> str | None: ...
    @property
    def ok(self) -> bool: ...
    def raise_for_error(self) -> None: ...

class AsyncResolver:
    def __init__(
        self,
        *,
        queue_capacity: int = 1024,
        result_capacity: int = 128,
        max_batch_size: int = 256,
        max_batch_latency_ms: int = 5,
        providers: Sequence[AnalysisProvider],
        tenant_id: str = "default",
        worker_threads: int = 2,
        pool_max_idle: int = 4,
        host_snapshot: int = 0,
        candidate_snapshot: int = 0,
        configuration_hash: bytes | None = None,
        ledger_root: str | PathLike[str] | None = None,
        ledger_path: str | PathLike[str] | None = None,
        candidate_log_prior: float = 0.0,
        new_log_prior: float = 0.0,
        noise_log_prior: float = -4.0,
        history_capacity: int = 16,
    ) -> None: ...
    def register_tenant(
        self,
        tenant_id: str,
        *,
        providers: Sequence[AnalysisProvider],
        host_snapshot: int = 0,
        candidate_snapshot: int = 0,
        configuration_hash: bytes | None = None,
    ) -> None: ...
    def submit(
        self, observation: Observation, *, tenant_id: str | None = None
    ) -> int: ...
    def flush(self, *, tenant_id: str | None = None) -> None: ...
    def flush_all(self) -> None: ...
    def try_result(self) -> BatchResult | None: ...
    def next_result(
        self, timeout_seconds: float | None = None
    ) -> Awaitable[BatchResult]: ...
    def close(self) -> None: ...
    def wait_closed(self) -> Awaitable[None]: ...
    @property
    def closed(self) -> bool: ...
    @property
    def stopped(self) -> bool: ...
    @property
    def queue_depth(self) -> int: ...

class HotWorkspace:
    def __init__(self, capacity: int = 0) -> None: ...
    def insert(
        self,
        identity_id: int,
        *,
        last_activation_micros: int = 0,
        commit_version: int = 0,
        summary_capacity: int = 0,
        history_capacity: int = 16,
    ) -> bool: ...
    def get(self, identity_id: int) -> tuple[int, int, int] | None: ...
    def evict_before(self, cutoff_micros: int) -> list[int]: ...
    def identities(self) -> list[int]: ...
    def __len__(self) -> int: ...

class MemoryKvBackend:
    def get(self, key: bytes) -> bytes | None: ...
    def put(self, key: bytes, value: bytes) -> None: ...
    def delete(self, key: bytes) -> None: ...
    def prefix_scan(self, prefix: bytes) -> list[tuple[bytes, bytes]]: ...

class HostGraph:
    def __init__(
        self,
        predicates: Sequence[str],
        *,
        node_capacity: int = 0,
        edge_capacity: int = 0,
    ) -> None: ...
    def add_node(self, kind: str, id: int) -> None: ...
    def materialize(
        self,
        role: str,
        source_id: int,
        target_id: int,
        decision_id: int,
        commit_version: int,
        materialization_id: int,
    ) -> str: ...
    @property
    def node_count(self) -> int: ...
    @property
    def edge_count(self) -> int: ...

class InteroperabilityProjector:
    def __init__(self, base_iri: str, rdf_profile: str = "1.2") -> None: ...
    def shacl(self) -> str: ...

__version__: str

class LocalOccurrence:
    @property
    def installation(self) -> str: ...
    @property
    def key(self) -> str: ...
    @property
    def revision(self) -> str: ...

class LocalOperation: ...

class LocalLane:
    """Private fixture with no ledger, external effects or shared authority."""

    def __init__(
        self,
        tenant: str,
        scope: str,
        generation: str,
        capacity: int,
        solve: Callable[[list[LocalOccurrence]], list[tuple[int, float]]],
    ) -> None: ...
    def occurrence(
        self, installation: str, key: str, revision: str
    ) -> LocalOccurrence: ...
    def submit_batch(
        self, operation: int, rows: list[LocalOccurrence]
    ) -> LocalOperation: ...
    def status(self, op: LocalOperation) -> str: ...
    def cancel(self, op: LocalOperation) -> None: ...
    def await_result(
        self, op: LocalOperation, timeout_ms: int
    ) -> list[float]: ...
    def close(self) -> None: ...

class LocalEvidence:
    """An original record, its independent origin and immutable private pins."""

    def __init__(
        self,
        tenant: str,
        scope: str,
        generation: str,
        installation: str,
        key: str,
        revision: str,
        origin: str,
    ) -> None: ...

class LocalCollective:
    """Private, memory-only native inference over a pinned joint log energy."""

    def __init__(
        self,
        rows: tuple[LocalEvidence, ...],
        model_revision: str,
        log_weights: tuple[float, ...],
        capacity: int,
    ) -> None: ...
    def submit_batch(
        self, operation: int, rows: tuple[LocalEvidence, ...]
    ) -> LocalOperation: ...
    def status(self, op: LocalOperation) -> str: ...
    def cancel(self, op: LocalOperation) -> None: ...
    def await_result(
        self, op: LocalOperation, timeout_ms: int
    ) -> list[float]: ...
    def invalidate(self) -> None: ...
    def close(self) -> None: ...

def retrieval(
    pin: bytes,
    revisions: tuple[bytes, ...],
    structured: tuple[tuple[int, int], ...],
    documents: tuple[tuple[int, ...], ...],
    contexts: tuple[tuple[int, ...], ...],
) -> tuple[list[tuple[int, int, list[int]]], list[tuple[int, int, int]]]:
    """Collect direct pairs and costs for the public retrieval benchmark."""
    ...

def indexed_retrieval(
    pin: bytes,
    revisions: tuple[bytes, ...],
    structured: tuple[tuple[int, int], ...],
    documents: tuple[tuple[int, ...], ...],
    contexts: tuple[tuple[int, ...], ...],
) -> tuple[list[tuple[int, int, list[int]]], list[tuple[int, int, int]]]:
    """Index direct pairs and costs for the public retrieval benchmark."""
    ...

def ordered_panel(
    rows: tuple[tuple[float, ...], ...],
) -> tuple[list[int], float, list[tuple[int, int, float]]]:
    """Evaluate one triangular public benchmark and its greedy partition."""
    ...

class IdentityHost(Protocol):
    """Synchronous exclusive lease over an authorized resolution history."""

    def approved_publication(self) -> bytes | None:
        """Return the independently approved original publish payload."""
        ...
    def features(self) -> str: ...
    def rescore(
        self, pairs: list[tuple[int, int]]
    ) -> list[tuple[int, int, str, float, float]]: ...
    def check(self, phase: str, payload: str) -> bool: ...
    def get(self, key: bytes) -> bytes | None: ...
    def has_key_in_range(self, first: bytes, end: bytes) -> bool:
        """Return whether a binary key exists in [first, end) by indexed seek."""
        ...
    def write(self, records: list[tuple[bytes, bytes]]) -> None: ...
    def predict(
        self,
    ) -> tuple[float, bytes, list[tuple[int, int, str, float, float]]]: ...
    def replace(self, operation: str, timeline: str) -> bool: ...

def resolve_identity(
    spec: str, owner: IdentityHost, deliver: bool, resume: bool
) -> tuple[
    int,
    bool,
    str,
    str,
    list[tuple[list[int], float]],
    list[tuple[int, int, float]],
]:
    """Run the native proposal use case inside the caller's authority fence."""
    ...

def partition_registry() -> str:
    """JSON inventory of profiles, properties, routes and parameter names."""
    ...

def latent_sample(request: str) -> str:
    """Sample categorical-redraw/v1 on an authorized research projection."""
    ...

def population_sample(request: str) -> str:
    """Run global population-gibbs/v1 on authorized energies without publication."""
    ...

def partition_review(request: str) -> str:
    """Exact private loss comparison for 2–6 observations, without writes."""
    ...

def general_truth_calibrate_v1(request: str) -> str:
    """Estimate private stage rates from verified counts in one comparable group."""

def general_truth_reseat_v1(request: str) -> str:
    """Resample all tables for private zero-discount trajectory comparisons."""

def general_truth_v1(request: str) -> str:
    """Assess one private set history and its conditional partition uncertainty."""

def general_token_partition_v1(request: str) -> str:
    """Score one authorized complete partition over the private finite order design."""

def general_token_strength_v1(request: str) -> str:
    """Evaluate one renormalized private joint distortion from the fixed research grid."""

def general_token_v1(request: str) -> str:
    """Evaluate the private training-only token channel for alternative parents."""
    ...

def general_sample_risk_v1(request: str) -> str:
    """Compare hypothetical private actions from equal-weight partition draws."""
    ...

def general_pair_condition_v1(request: str) -> str:
    """Return private conditional link and separation series in draw-major order."""
    ...

def general_subset_v1(request: str) -> str:
    """Return private exact marginals and loss summaries through twelve rows."""
    ...

def general_learn_v1(request: str) -> str:
    """Predict privately from independent training rosters with optional reviews."""
    ...

def general_fit(request: str) -> str:
    """Fit a finite interaction grid to preauthorized training groups."""
    ...

def general_infer(request: str) -> str:
    """Evaluate an unprivileged general research projection."""
    ...

def general_study_v1(request: str) -> str:
    """Return confidential samples and traces for a preauthorized L1 study."""
    ...

def general_decide(request: str) -> str:
    """Compare bounded research decisions without publishing identities."""
    ...
