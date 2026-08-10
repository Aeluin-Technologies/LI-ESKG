from __future__ import annotations

import asyncio
import math
from pathlib import Path

import licorne


def observation(
    identifier: int, payload: bytes | None = None
) -> licorne.Observation:
    return licorne.Observation(
        identifier,
        1,
        1,
        identifier * 1_000,
        payload or f"observation-{identifier}".encode(),
        quality_schema=91,
        quality_payload=b"galadril-analysis-v1",
    )


def test_foundational_contracts_and_h3() -> None:
    london = licorne.GeoPoint(51.5074, -0.1278)
    nearby = licorne.GeoPoint(51.50741, -0.12779)
    assert london.distance_to(nearby) > 0.0

    index = licorne.H3CandidateIndex(9, 1)
    cell = index.register(42, london, 10.0)
    assert cell == index.cell(london)
    assert index.query(nearby, 10.0) == [42]
    assert index.remove(42)
    assert index.query(nearby, 10.0) == []

    covariance = licorne.Covariance2D(100.0, 0.0, 1.0)
    origin = licorne.SpatialGaussian2D(0.0, 0.0, covariance)
    assert origin.log_likelihood(
        licorne.SpatialGaussian2D(2.0, 0.0, covariance)
    ) > origin.log_likelihood(licorne.SpatialGaussian2D(0.0, 2.0, covariance))


def test_direct_collective_solver() -> None:
    solver = licorne.SumProductSolver()
    factor = licorne.FactorTable([0], [3], [0.0, -8.0, -12.0])
    result = solver.solve([[7]], [factor])
    assert result.exact
    distribution = result.distributions[0]
    assert distribution.probability("identity:7") is not None
    assert math.isclose(
        sum(probability for _, probability in distribution.entries),
        1.0,
        rel_tol=1.0e-12,
        abs_tol=1.0e-15,
    )


def test_dynamic_python_provider_creates_then_matches() -> None:
    class Provider:
        provider_id = 7
        schema_id = 91
        model_version = 3
        calibration_id = 2

        def __init__(self) -> None:
            self.identities: list[int] = []

        def generate_candidates(
            self,
            observations: list[licorne.Observation],
            context: licorne.ProviderContext,
        ) -> list[list[int]]:
            assert context.candidate_snapshot == 44
            return [list(self.identities) for _ in observations]

        def emit_factors(
            self,
            observations: list[licorne.Observation],
            candidates: list[list[licorne.Candidate]],
            context: licorne.ProviderContext,
        ) -> list[licorne.FactorTable]:
            del observations, context
            factors: list[licorne.FactorTable] = []
            for variable, domain in enumerate(candidates):
                potentials = [0.0] * len(domain) + [-12.0, -16.0]
                contribution = licorne.ScoreContribution(
                    0.0,
                    "log_likelihood_ratio",
                    self.provider_id,
                    self.model_version,
                    self.calibration_id,
                    "synthetic-test",
                )
                factors.append(
                    licorne.FactorTable(
                        [variable],
                        [len(potentials)],
                        potentials,
                        contributions=[contribution],
                    )
                )
            return factors

    async def scenario() -> None:
        provider = Provider()
        resolver = licorne.AsyncResolver(
            providers=[provider],
            candidate_snapshot=44,
            max_batch_latency_ms=1,
        )
        first_ticket = resolver.submit(observation(1, b"document-analysis"))
        first = await resolver.next_result(5.0)
        first.raise_for_error()
        assert first.tickets == [first_ticket]
        created = first.resolutions[0]
        assert created.action == "create"
        assert created.identity_id is not None
        provider.identities.append(created.identity_id)

        second_ticket = resolver.submit(observation(2, b"face-analysis"))
        second = await resolver.next_result(5.0)
        second.raise_for_error()
        assert second.tickets == [second_ticket]
        matched = second.resolutions[0]
        assert matched.action == "assign"
        assert matched.identity_id == created.identity_id
        resolver.close()

    asyncio.run(scenario())


def test_provider_can_link_directly_to_cold_host_identity() -> None:
    class HostProvider:
        provider_id = 8
        schema_id = 92
        model_version = 1
        calibration_id = 1

        def generate_candidates(
            self,
            observations: list[licorne.Observation],
            context: licorne.ProviderContext,
        ) -> list[list[licorne.Candidate]]:
            del context
            return [
                [licorne.Candidate.known(3, "person/ada", 77)]
                for _ in observations
            ]

        def emit_factors(
            self,
            observations: list[licorne.Observation],
            candidates: list[list[licorne.Candidate]],
            context: licorne.ProviderContext,
        ) -> list[licorne.FactorTable]:
            del observations, context
            return [
                licorne.FactorTable(
                    [variable],
                    [len(domain) + 2],
                    [0.0] * len(domain) + [-12.0, -16.0],
                )
                for variable, domain in enumerate(candidates)
            ]

    async def scenario() -> None:
        resolver = licorne.AsyncResolver(
            providers=[HostProvider()],
            host_snapshot=77,
            max_batch_latency_ms=1,
        )
        resolver.submit(observation(3, b"cold-host-reference"))
        batch = await resolver.next_result(5.0)
        batch.raise_for_error()
        resolution = batch.resolutions[0]
        assert resolution.action == "assign_known"
        assert resolution.host_reference == (3, "person/ada", 77)
        resolver.close()

    asyncio.run(scenario())


def test_persistent_restart_resumes_identity_sequence(tmp_path: Path) -> None:
    class PriorProvider:
        provider_id = 9
        schema_id = 93
        model_version = 1
        calibration_id = 1

        def generate_candidates(
            self,
            observations: list[licorne.Observation],
            context: licorne.ProviderContext,
        ) -> list[list[int]]:
            del context
            return [[] for _ in observations]

        def emit_factors(
            self,
            observations: list[licorne.Observation],
            candidates: list[list[licorne.Candidate]],
            context: licorne.ProviderContext,
        ) -> list[licorne.FactorTable]:
            del observations, candidates, context
            return []

    async def resolve_once(identifier: int) -> int:
        resolver = licorne.AsyncResolver(
            providers=[PriorProvider()],
            ledger_path=tmp_path / "ledger",
            max_batch_latency_ms=1,
        )
        resolver.submit(observation(identifier))
        batch = await resolver.next_result(5.0)
        batch.raise_for_error()
        identity = batch.resolutions[0].identity_id
        assert identity is not None
        resolver.close()
        await resolver.wait_closed()
        return identity

    async def scenario() -> None:
        first = await resolve_once(10)
        second = await resolve_once(11)
        assert second > first

    asyncio.run(scenario())


def test_host_storage_workspace_and_shacl() -> None:
    workspace = licorne.HotWorkspace(2)
    assert not workspace.insert(1, last_activation_micros=1)
    assert workspace.get(1) == (1, 1, 0)
    assert workspace.evict_before(2) == [1]

    backend = licorne.MemoryKvBackend()
    backend.put(b"key", b"value")
    assert backend.get(b"key") == b"value"

    graph = licorne.HostGraph(
        ["triggers", "leadsTo", "evolution", "contain", "occur", "influence"]
    )
    graph.add_node("event", 1)
    graph.add_node("physical", 2)
    graph.materialize("occur", 1, 2, 1, 1, 1)
    assert graph.edge_count == 1

    projector = licorne.InteroperabilityProjector("https://example.test/li/")
    assert "li:DecisionShape" in projector.shacl()
