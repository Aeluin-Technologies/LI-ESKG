"""End-to-end dynamic-provider examples for the native async resolver."""

from __future__ import annotations

import asyncio
import math
import struct
from typing import Protocol

import licorne


DOCUMENT = 1
FACE = 2
SPATIAL = 3
_SPATIAL_PAYLOAD = struct.Struct("!ddf")


def spatial_observation(
    identifier: int,
    latitude: float,
    longitude: float,
    accuracy_meters: float,
) -> licorne.Observation:
    """Builds opaque Galadril output containing one validated spatial analysis."""
    return licorne.Observation(
        identifier,
        1,
        SPATIAL,
        identifier * 1_000,
        _SPATIAL_PAYLOAD.pack(latitude, longitude, accuracy_meters),
        quality_schema=103,
        quality_payload=b"mock-spatial-v1",
    )


def analyzed_observation(
    identifier: int, modality: int, payload: bytes
) -> licorne.Observation:
    """Builds modality-neutral evidence produced by an upstream AI pipeline."""
    return licorne.Observation(
        identifier,
        1,
        modality,
        identifier * 1_000,
        payload,
        quality_schema=100 + modality,
        quality_payload=b"mock-calibration-v1",
    )


def _log_odds(probability: float) -> float:
    """Converts a strictly bounded calibrated probability to log odds."""
    bounded = min(max(probability, 1.0e-9), 1.0 - 1.0e-9)
    return math.log(bounded / (1.0 - bounded))


class SpatialMockModel:
    """Mock calibrated model standing in for a client-owned spatial model."""

    __slots__ = ()

    def match_probability(
        self,
        observed: licorne.SpatialComponent,
        known: licorne.SpatialComponent,
    ) -> float:
        """Returns a dummy calibrated score based on a 100-meter gate."""
        return (
            0.99 if observed.point.distance_to(known.point) <= 100.0 else 0.01
        )


class SpatialProvider:
    """Optional H3 gating plus client-defined probabilistic scoring."""

    provider_id = 30
    schema_id = 103
    model_version = 1
    calibration_id = 1

    __slots__ = ("index", "model")

    def __init__(self) -> None:
        self.index = licorne.H3CandidateIndex(9, 1)
        self.model = SpatialMockModel()

    @staticmethod
    def decode(observation: licorne.Observation) -> licorne.SpatialComponent:
        """Parses provider-owned bytes into a spatial component."""
        payload = observation.payload
        if payload is None:
            raise ValueError("spatial observations require inline payloads")
        latitude, longitude, accuracy = _SPATIAL_PAYLOAD.unpack(payload)
        return licorne.SpatialComponent(
            licorne.GeoPoint(latitude, longitude), accuracy
        )

    def generate_candidates(
        self,
        observations: list[licorne.Observation],
        context: licorne.ProviderContext,
    ) -> list[list[int]]:
        """Uses H3 only for observations declared as spatial."""
        del context
        groups: list[list[int]] = []
        for observation in observations:
            if observation.modality != SPATIAL:
                groups.append([])
                continue
            spatial = self.decode(observation)
            groups.append(
                self.index.query(spatial.point, spatial.accuracy_meters)
            )
        return groups

    def emit_factors(
        self,
        observations: list[licorne.Observation],
        candidates: list[list[licorne.Candidate]],
        context: licorne.ProviderContext,
    ) -> list[licorne.FactorTable]:
        """Calibrates gated locations into unary probabilistic factors."""
        del context
        factors: list[licorne.FactorTable] = []
        for variable, (observation, domain) in enumerate(
            zip(observations, candidates, strict=True)
        ):
            if observation.modality != SPATIAL or not domain:
                continue
            observed = self.decode(observation)
            scores: list[float] = []
            for candidate in domain:
                identity = candidate.identity_id
                known = None if identity is None else self.index.get(identity)
                probability = (
                    1.0e-9
                    if known is None
                    else self.model.match_probability(observed, known)
                )
                scores.append(_log_odds(probability))
            scores.extend([-12.0, -16.0])
            factors.append(
                licorne.FactorTable(
                    [variable],
                    [len(scores)],
                    scores,
                    contributions=[
                        licorne.ScoreContribution(
                            max(scores[:-2]),
                            "log_likelihood_ratio",
                            self.provider_id,
                            self.model_version,
                            self.calibration_id,
                            "mock distance calibration within H3 gate",
                        )
                    ],
                )
            )
        return factors


class MockAiModel(Protocol):
    """Client model contract intentionally owned outside LI-ESKG."""

    def match_probability(self, payload: bytes) -> float:
        """Returns a calibrated probability for one candidate person."""
        ...


class DocumentMockModel:
    """Dummy document entity-linking model."""

    __slots__ = ()

    def match_probability(self, payload: bytes) -> float:
        """Returns high probability when the extracted name is recognized."""
        return 0.97 if b"Lovelace" in payload else 0.05


class FaceMockModel:
    """Dummy face-recognition model."""

    __slots__ = ()

    def match_probability(self, payload: bytes) -> float:
        """Returns high probability for the fixture embedding."""
        return 0.995 if payload == b"face-embedding:ada" else 0.01


class ModalityProvider:
    """Dynamic adapter that keeps AI implementation details out of LI-ESKG."""

    __slots__ = (
        "provider_id",
        "schema_id",
        "model_version",
        "calibration_id",
        "modality",
        "model",
        "identity",
    )

    def __init__(
        self,
        *,
        provider_id: int,
        modality: int,
        model: MockAiModel,
    ) -> None:
        self.provider_id = provider_id
        self.schema_id = 100 + modality
        self.model_version = 1
        self.calibration_id = 1
        self.modality = modality
        self.model = model
        self.identity: int | None = None

    def generate_candidates(
        self,
        observations: list[licorne.Observation],
        context: licorne.ProviderContext,
    ) -> list[list[int]]:
        """Queries the client index only for this provider's modality."""
        del context
        return [
            [self.identity]
            if observation.modality == self.modality
            and self.identity is not None
            else []
            for observation in observations
        ]

    def emit_factors(
        self,
        observations: list[licorne.Observation],
        candidates: list[list[licorne.Candidate]],
        context: licorne.ProviderContext,
    ) -> list[licorne.FactorTable]:
        """Converts mock AI probabilities into typed LI-ESKG evidence."""
        del context
        factors: list[licorne.FactorTable] = []
        for variable, (observation, domain) in enumerate(
            zip(observations, candidates, strict=True)
        ):
            if observation.modality != self.modality or not domain:
                continue
            payload = observation.payload
            if payload is None:
                raise ValueError("mock AI observations require inline payloads")
            score = _log_odds(self.model.match_probability(payload))
            potentials = [score] * len(domain) + [-12.0, -16.0]
            factors.append(
                licorne.FactorTable(
                    [variable],
                    [len(potentials)],
                    potentials,
                    contributions=[
                        licorne.ScoreContribution(
                            score,
                            "log_likelihood_ratio",
                            self.provider_id,
                            self.model_version,
                            self.calibration_id,
                            "mock client AI calibration",
                        )
                    ],
                )
            )
        return factors


async def _forward_result(
    resolver: licorne.AsyncResolver,
    notifications: asyncio.Queue[licorne.BatchResult],
) -> None:
    """Forwards one native result to a Galadril-style asyncio queue."""
    result = await resolver.next_result(5.0)
    await notifications.put(result)


def test_spatial_pipeline_resolves_two_locations_to_one_identity() -> None:
    """Compares optional H3 gating with native probabilistic resolution."""

    async def scenario() -> None:
        provider = SpatialProvider()
        resolver = licorne.AsyncResolver(
            providers=[provider], max_batch_latency_ms=1
        )
        first_observation = spatial_observation(1, 51.5074, -0.1278, 20.0)
        resolver.submit(first_observation)
        first = await resolver.next_result(5.0)
        first.raise_for_error()
        identity = first.resolutions[0].identity_id
        assert identity is not None
        spatial = provider.decode(first_observation)
        provider.index.register(
            identity, spatial.point, spatial.accuracy_meters
        )

        resolver.submit(spatial_observation(2, 51.5074, -0.12779, 20.0))
        second = await resolver.next_result(5.0)
        second.raise_for_error()
        assert second.resolutions[0].action == "assign"
        assert second.resolutions[0].identity_id == identity

        resolver.submit(spatial_observation(3, 40.7128, -74.0060, 20.0))
        far = await resolver.next_result(5.0)
        far.raise_for_error()
        assert far.resolutions[0].action == "create"
        assert far.resolutions[0].identity_id != identity
        resolver.close()
        await resolver.wait_closed()

    asyncio.run(scenario())


def test_document_and_face_pipelines_notify_the_same_person() -> None:
    """Links separate document and face analyses in one collective batch."""

    async def scenario() -> None:
        document = ModalityProvider(
            provider_id=40, modality=DOCUMENT, model=DocumentMockModel()
        )
        face = ModalityProvider(
            provider_id=41, modality=FACE, model=FaceMockModel()
        )
        resolver = licorne.AsyncResolver(
            providers=[document, face], max_batch_latency_ms=50
        )
        resolver.submit(
            analyzed_observation(10, DOCUMENT, b"document: Ada Lovelace")
        )
        seeded = await resolver.next_result(5.0)
        seeded.raise_for_error()
        identity = seeded.resolutions[0].identity_id
        assert identity is not None
        document.identity = identity
        face.identity = identity

        notifications: asyncio.Queue[licorne.BatchResult] = asyncio.Queue()
        forwarding = asyncio.create_task(
            _forward_result(resolver, notifications)
        )
        tickets = {
            resolver.submit(
                analyzed_observation(11, DOCUMENT, b"document: A. Lovelace")
            ),
            resolver.submit(
                analyzed_observation(12, FACE, b"face-embedding:ada")
            ),
        }
        resolver.flush()
        linked = await notifications.get()
        await forwarding
        linked.raise_for_error()

        assert set(linked.tickets) == tickets
        assert len(linked.resolutions) == 2
        assert all(item.action == "assign" for item in linked.resolutions)
        assert {item.identity_id for item in linked.resolutions} == {identity}
        resolver.close()
        await resolver.wait_closed()

    asyncio.run(scenario())
