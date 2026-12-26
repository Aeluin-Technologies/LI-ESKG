"""Differential checks for the native private closed-world energy profile."""

import itertools
import math
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import licorne


def evidence(
    key: int, generation: str = "g", origin: str | None = None
) -> licorne.LocalEvidence:
    return licorne.LocalEvidence(
        "tenant", "owner", generation, str(key), "7", "r", origin or str(key)
    )


def oracle(n: int, weights: tuple[float, ...]) -> list[float]:
    """Enumerate canonical set partitions with a separate noise state."""
    totals = [0.0] * n
    mass = 0.0
    axes = [range(i + 2) for i in range(n)]
    for state, log_mass in zip(itertools.product(*axes), weights, strict=True):
        labels = [None if v == i + 1 else v for i, v in enumerate(state)]
        blocks = list(dict.fromkeys(v for v in labels if v is not None))
        if blocks != list(range(len(blocks))):
            continue
        weight = math.exp(log_mass)
        mass += weight
        for i, v in enumerate(labels):
            if v is not None and v == labels[-1]:
                totals[i] += weight
    return [v / mass for v in reversed(totals)]


@pytest.mark.parametrize("size", range(1, 7))
def test_joint_solver_in_caller_order(size: int) -> None:
    rows = tuple(evidence(i) for i in reversed(range(size)))
    weights = tuple(
        math.log((i % 5) + 1) for i in range(math.factorial(size + 1))
    )
    lane = licorne.LocalCollective(rows, "model-1", weights, 1)
    try:
        op = lane.submit_batch(1, rows)
        assert lane.await_result(op, 3000) == pytest.approx(
            oracle(size, weights), abs=1e-12, rel=0
        )
    finally:
        lane.close()


def test_rejects_mixed_origins_and_shape_before_admission() -> None:
    x, y = evidence(0), evidence(1)
    for rows in [
        (x, x),
        (x, evidence(1, "stale")),
        (x, evidence(1, origin="0")),
    ]:
        with pytest.raises(ValueError):
            licorne.LocalCollective(rows, "model", (0.0,) * 6, 1)
    for weights in [(0.0,) * 7, (0.0,) * 5, (0.0,) * 5 + (math.nan,)]:
        with pytest.raises(ValueError):
            licorne.LocalCollective((x, y), "model", weights, 1)
    with pytest.raises(ValueError):
        licorne.LocalCollective(
            tuple(evidence(i) for i in range(7)), "model", (), 1
        )


def test_capacity_cancellation_and_generation_retirement() -> None:
    rows = (evidence(0), evidence(1))
    lane = licorne.LocalCollective(rows, "model", (0.0,) * 6, 1)
    sibling = licorne.LocalCollective(rows, "model", (0.0,) * 6, 1)
    try:
        for bad in [
            rows[::-1],
            (rows[0], evidence(1, "other")),
            (rows[0], evidence(1, origin="foreign")),
        ]:
            with pytest.raises(ValueError):
                lane.submit_batch(1, bad)
        op = lane.submit_batch(1, rows)
        with pytest.raises(licorne.ResolutionError):
            sibling.status(op)
        lane.cancel(op)
        with pytest.raises(licorne.QueueFullError):
            lane.submit_batch(2, rows)
        with pytest.raises(licorne.ResolutionError, match="cancelled"):
            lane.await_result(op, 3000)
        pending = lane.submit_batch(2, rows)
        deadline = time.monotonic() + 3
        while lane.status(pending) != "ready":
            assert time.monotonic() < deadline
        lane.invalidate()
        with pytest.raises(licorne.ResolutionError):
            lane.await_result(pending, 3000)
        with pytest.raises(licorne.ResolutionError):
            lane.submit_batch(3, rows)
        with pytest.raises(licorne.ResolutionError):
            lane.submit_batch(3, rows[::-1])
        assert sibling.await_result(
            sibling.submit_batch(1, rows), 3000
        ) == pytest.approx([0.6, 0.2])
    finally:
        lane.close()
        sibling.close()


def test_concurrent_close_is_idempotent_and_joins_without_gil() -> None:
    rows = tuple(evidence(i) for i in range(6))
    lane = licorne.LocalCollective(rows, "model", (0.0,) * 5040, 8)
    ops = [lane.submit_batch(k, rows) for k in range(1, 9)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        waiter = pool.submit(lane.await_result, ops[-1], 3000)
        close = pool.submit(lane.close)
        lane.close()
        close.result(timeout=5)
        try:
            assert len(waiter.result(timeout=5)) == len(rows)
        except (licorne.ResolverClosedError, licorne.ResolutionError):
            pass
    with pytest.raises(licorne.ResolverClosedError):
        lane.status(ops[0])


def test_ready_cancel_and_close_race_cannot_duplicate_delivery() -> None:
    rows = (evidence(0), evidence(1))
    lane = licorne.LocalCollective(rows, "model", (0.0,) * 6, 1)
    try:
        op = lane.submit_batch(1, rows)
        deadline = time.monotonic() + 3
        while lane.status(op) != "ready":
            assert time.monotonic() < deadline

        with ThreadPoolExecutor(max_workers=4) as pool:
            readers = [
                pool.submit(lane.await_result, op, 3000) for _ in range(2)
            ]
            cancel = pool.submit(lane.cancel, op)
            stop = pool.submit(lane.close)
            stop.result(timeout=5)
            delivered = 0
            for reader in readers:
                try:
                    assert reader.result(timeout=5) == pytest.approx([0.6, 0.2])
                    delivered += 1
                except (licorne.ResolverClosedError, licorne.ResolutionError):
                    pass
            try:
                cancel.result(timeout=5)
                assert delivered == 0
            except (licorne.ResolverClosedError, licorne.ResolutionError):
                pass
            assert delivered <= 1
    finally:
        lane.close()


def test_exhausted_evidence_history_never_recycles_keys() -> None:
    rows = (evidence(0),)
    lane = licorne.LocalCollective(rows, "model", (0.0, 0.0), 1)
    try:
        for key in range(1, 1025):
            op = lane.submit_batch(key, rows)
            assert lane.await_result(op, 3000) == pytest.approx([0.5])
        with pytest.raises(ValueError):
            lane.submit_batch(1, rows)
        pending = lane.submit_batch(1025, rows)
        with pytest.raises(licorne.QueueFullError):
            lane.await_result(pending, 3000)
    finally:
        lane.close()
