"""Single-owner sealed scheduling and legacy cancellation characterization."""

from threading import Event

import pytest

import licorne


def test_sealed_membership_and_private_capacity() -> None:
    seen: list[list[str]] = []

    def solve(rows: list[licorne.LocalOccurrence]) -> list[tuple[int, float]]:
        seen.append([row.installation for row in rows])
        return [(1, 0.9), (0, 0.8 if rows[1].key == "7" else 0.2)]

    a = licorne.LocalLane("a", "s", "g", 1, solve)
    b = licorne.LocalLane("b", "s", "g", 1, solve)
    try:
        x = a.occurrence("left", "7", "r")
        y = a.occurrence("right", "7", "r")
        z = b.occurrence("left", "7", "r")
        with pytest.raises(ValueError):
            a.submit_batch(1, [x, z])
        with pytest.raises(ValueError):
            a.submit_batch(1, [x, x])
        assert seen == []
        op = a.submit_batch(1, [x, y])
        with pytest.raises(licorne.QueueFullError):
            a.submit_batch(2, [x, y])
        other = b.submit_batch(1, [z, b.occurrence("right", "8", "r")])
        assert b.await_result(other, 2000) == [0.2, 0.9]
        assert a.await_result(op, 2000) == [0.8, 0.9]
        assert seen == [["left", "right"]] * 2
    finally:
        a.close()
        b.close()


def test_timeout_and_cancellation_keep_slot_until_settlement() -> None:
    started, release = Event(), Event()

    def solve(rows: list[licorne.LocalOccurrence]) -> list[tuple[int, float]]:
        started.set()
        assert release.wait(3)
        return [(0, 0.5)]

    lane = licorne.LocalLane("a", "s", "g", 1, solve)
    try:
        x = lane.occurrence("left", "7", "r")
        op = lane.submit_batch(1, [x])
        assert started.wait(2)
        assert lane.status(op) == "running"
        with pytest.raises(TimeoutError):
            lane.await_result(op, 0)
        lane.cancel(op)
        with pytest.raises(licorne.QueueFullError):
            lane.submit_batch(2, [x])
        release.set()
        with pytest.raises(licorne.ResolutionError, match="cancelled"):
            lane.await_result(op, 2000)
    finally:
        release.set()
        lane.close()


@pytest.mark.parametrize(
    "reply",
    [[(0, 0.1), (0, 0.2)], [(0, 0.1)], [(1, float("nan")), (0, 0.4)]],
)
def test_rejects_malformed_callback(reply: list[tuple[int, float]]) -> None:
    lane = licorne.LocalLane("a", "s", "g", 1, lambda _: reply)
    try:
        x = lane.occurrence("left", "7", "r")
        y = lane.occurrence("right", "7", "r")
        op = lane.submit_batch(1, [x, y])
        with pytest.raises(licorne.ResolutionError, match="provider failed"):
            lane.await_result(op, 2000)
    finally:
        lane.close()
