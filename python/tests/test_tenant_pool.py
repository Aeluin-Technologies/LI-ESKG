"""Tenant isolation, ledger paths, and fair scheduling integration tests."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

import licorne


class NewIdentityProvider:
    """Minimal provider whose open-world posterior always selects `new`."""

    provider_id = 70
    schema_id = 170
    model_version = 1
    calibration_id = 1

    __slots__ = ("delay_seconds", "expected_snapshot")

    def __init__(
        self,
        delay_seconds: float = 0.0,
        expected_snapshot: int = 0,
    ) -> None:
        self.delay_seconds = delay_seconds
        self.expected_snapshot = expected_snapshot

    def generate_candidates(
        self,
        observations: list[licorne.Observation],
        context: licorne.ProviderContext,
    ) -> list[list[int]]:
        """Returns no closed-world candidates after optional mock CPU work."""
        assert context.candidate_snapshot == self.expected_snapshot
        if self.delay_seconds > 0.0:
            time.sleep(self.delay_seconds)
        return [[] for _ in observations]

    def emit_factors(
        self,
        observations: list[licorne.Observation],
        candidates: list[list[licorne.Candidate]],
        context: licorne.ProviderContext,
    ) -> list[licorne.FactorTable]:
        """Leaves explicit `new` and `noise` priors to the native solver."""
        del observations, candidates, context
        return []


def observation(identifier: int, tenant: str) -> licorne.Observation:
    """Creates an observation whose identifier may repeat across tenants."""
    return licorne.Observation(
        identifier,
        1,
        1,
        identifier * 1_000,
        f"{tenant}-secret-{identifier}".encode(),
        quality_schema=170,
        quality_payload=f"{tenant}-quality".encode(),
    )


def test_tenants_keep_independent_ledgers_and_identity_sequences() -> None:
    """Proves identical evidence IDs never collide across tenant runtimes."""

    async def scenario() -> None:
        resolver = licorne.AsyncResolver(
            tenant_id="tenant-a",
            providers=[NewIdentityProvider(expected_snapshot=11)],
            candidate_snapshot=11,
            worker_threads=2,
            pool_max_idle=2,
            max_batch_size=1,
        )
        resolver.register_tenant(
            "tenant-b",
            providers=[NewIdentityProvider(expected_snapshot=22)],
            candidate_snapshot=22,
        )
        tickets = {
            resolver.submit(observation(1, "a")),
            resolver.submit(observation(1, "b"), tenant_id="tenant-b"),
        }
        resolver.flush_all()
        batches = [
            await resolver.next_result(5.0),
            await resolver.next_result(5.0),
        ]
        for batch in batches:
            batch.raise_for_error()
        assert {
            ticket for batch in batches for ticket in batch.tickets
        } == tickets
        assert {batch.tenant_id for batch in batches} == {
            "tenant-a",
            "tenant-b",
        }
        assert {batch.resolutions[0].identity_id for batch in batches} == {1}
        assert {batch.final_version for batch in batches} == {2}

        resolver.close()
        await resolver.wait_closed()

    asyncio.run(scenario())


def test_round_robin_prevents_one_tenant_from_starving_another() -> None:
    """Ensures a queued light tenant runs after one heavy tenant quantum."""

    async def scenario() -> None:
        resolver = licorne.AsyncResolver(
            tenant_id="heavy",
            providers=[NewIdentityProvider(0.02)],
            worker_threads=1,
            pool_max_idle=1,
            max_batch_size=1,
            max_batch_latency_ms=1_000,
            result_capacity=16,
        )
        resolver.register_tenant("light", providers=[NewIdentityProvider()])
        for identifier in range(1, 6):
            resolver.submit(observation(identifier, "heavy"))
        resolver.submit(observation(1, "light"), tenant_id="light")
        resolver.flush_all()

        first = await resolver.next_result(5.0)
        second = await resolver.next_result(5.0)
        first.raise_for_error()
        second.raise_for_error()
        assert [first.tenant_id, second.tenant_id] == ["heavy", "light"]

        resolver.close()
        await resolver.wait_closed()

    asyncio.run(scenario())


def test_ledger_root_enforces_direct_non_symlink_tenant_paths(
    tmp_path: Path,
) -> None:
    """Rejects traversal IDs and creates one direct ledger per tenant."""

    with pytest.raises(ValueError):
        licorne.AsyncResolver(
            tenant_id="../escape",
            providers=[NewIdentityProvider()],
            ledger_root=tmp_path,
        )

    async def scenario() -> None:
        root = tmp_path / "ledgers"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (root / "tenant-link").symlink_to(outside, target_is_directory=True)
        resolver = licorne.AsyncResolver(
            tenant_id="tenant-a",
            providers=[NewIdentityProvider()],
            ledger_root=root,
        )
        with pytest.raises(ValueError):
            resolver.register_tenant(
                "tenant/escape", providers=[NewIdentityProvider()]
            )
        with pytest.raises(ValueError):
            resolver.register_tenant(
                "tenant-link", providers=[NewIdentityProvider()]
            )
        resolver.register_tenant("tenant-b", providers=[NewIdentityProvider()])
        resolver.submit(observation(1, "a"))
        resolver.submit(observation(1, "b"), tenant_id="tenant-b")
        resolver.flush_all()
        for _ in range(2):
            batch = await resolver.next_result(5.0)
            batch.raise_for_error()
        resolver.close()
        await resolver.wait_closed()
        assert (root / "tenant-a").is_dir()
        assert (root / "tenant-b").is_dir()
        assert not (tmp_path / "escape").exists()

        legacy = licorne.AsyncResolver(
            providers=[NewIdentityProvider()],
            ledger_path=tmp_path / "legacy-single-tenant",
        )
        with pytest.raises(ValueError):
            legacy.register_tenant(
                "tenant-c", providers=[NewIdentityProvider()]
            )
        legacy.close()
        await legacy.wait_closed()

    asyncio.run(scenario())


def test_cancelled_legacy_waiter_allows_resolver_shutdown() -> None:
    """A cancelled receive does not replace explicit resolver shutdown."""

    async def scenario() -> None:
        resolver = licorne.AsyncResolver(providers=[NewIdentityProvider()])
        pending = asyncio.ensure_future(resolver.next_result(0.1))
        try:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        finally:
            resolver.close()
            await asyncio.wait_for(resolver.wait_closed(), 2.0)
        assert resolver.stopped

    asyncio.run(scenario())
