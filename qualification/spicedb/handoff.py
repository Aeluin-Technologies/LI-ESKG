"""One disposable PG15 primary and a physical standby on a private socket.

Only the BuildBuddy qualification harness creates this directory and permits
the stop. There is no production election, external fencing or policy writer
during this controlled transition. No database rows are emitted to the log.
"""

import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from time import monotonic, sleep

import psycopg
from li_publication import Database, Fence
from li_splink import Refused


def _run(command: str, *args: str, expected: int = 0) -> None:
    result = subprocess.run(
        [
            "/usr/sbin/runuser",
            "-u",
            "postgres",
            "--",
            f"/usr/lib/postgresql/15/bin/{command}",
            *args,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        timeout=90,
        check=False,
    )
    if result.returncode != expected:
        raise AssertionError(f"PG15 {command} exited {result.returncode}")


def _until(ready: Callable[[], bool]) -> None:
    deadline = monotonic() + 30
    while not ready():
        if monotonic() >= deadline:
            raise TimeoutError("standby replay not verified")
        sleep(0.1)


def _caught_up(db: Database, target: str) -> bool:
    return db.execute(
        "SELECT pg_is_in_recovery() AND pg_last_wal_replay_lsn() >= %s::pg_lsn",
        (target,),
    ).fetchone() == (True,)


def _snapshot(db: Database) -> list[list[tuple[object, ...]]]:
    from psycopg import sql

    tables = ("li_approval", "li_effect", "li_visible", "li_gate")
    return [
        db.execute(
            sql.SQL("SELECT * FROM {} ORDER BY 1,2").format(sql.Identifier(table))
        ).fetchall()
        for table in tables
    ]


def _db(socket: Path) -> Database:
    return psycopg.connect(
        host=str(socket),
        user="postgres",
        dbname="postgres",
        autocommit=True,
        connect_timeout=5,
    )


def controlled_handoff() -> None:
    """Refuse a lagging replica and a live old primary before promotion."""
    name = os.environ.get("LI_PG_HANDOFF", "")
    if name != os.environ.get("PGHOST") or not re.fullmatch(
        r"/tmp/li-pg\.[A-Za-z0-9]{8}", name
    ):
        raise Refused("dedicated handoff fixture required")
    root = Path(name)
    primary = root / "data"
    replica = root / "standby"
    if root.resolve() != root or primary.is_symlink() or replica.exists():
        raise Refused("unexpected test directory")

    with _db(root) as leader:
        if leader.execute(
            "SELECT current_setting('data_directory'), "
            "current_setting('listen_addresses'), pg_is_in_recovery()"
        ).fetchone() != (str(primary), "", False):
            raise Refused("unexpected primary")
        leader.execute("SELECT pg_advisory_lock(71017513)")
        if leader.execute("SELECT enabled FROM li_gate").fetchone() != (False,):
            raise Refused("policy change did not stop publication")
        _run(
            "pg_basebackup",
            "-D",
            str(replica),
            "-h",
            name,
            "-U",
            "postgres",
            "-R",
            "-X",
            "stream",
            "-c",
            "fast",
            "-w",
        )
        _run(
            "pg_ctl",
            "-D",
            str(replica),
            "-l",
            str(root / "standby.log"),
            "-o",
            f"-k {replica} -c listen_addresses=''",
            "-w",
            "start",
        )
        with _db(replica) as follower:
            if follower.execute(
                "SELECT pg_is_in_recovery(), current_setting('data_directory')"
            ).fetchone() != (True, str(replica)):
                raise Refused("unexpected standby")
            follower.execute("SELECT pg_wal_replay_pause()")
            leader.execute("CHECKPOINT")
            _until(
                lambda: (
                    follower.execute(
                        "SELECT pg_get_wal_replay_pause_state()"
                    ).fetchone()
                    == ("paused",)
                )
            )
            # Last allowed mutation while delivery is disabled. A stale
            # standby must never substitute an older fencing generation.
            if (
                leader.execute(
                    "UPDATE li_gate SET ticket=ticket+1 WHERE NOT enabled"
                ).rowcount
                != 1
            ):
                raise Refused("unfenced primary")
            coordinate = leader.execute(
                "SELECT pg_current_wal_flush_lsn()::text"
            ).fetchone()
            if coordinate is None or not isinstance(coordinate[0], str):
                raise Refused("missing replay target")
            target = coordinate[0]
            expected = _snapshot(leader)
            if _caught_up(follower, target) or _snapshot(follower) == expected:
                raise AssertionError("lag was not induced")
            follower.execute("SELECT pg_wal_replay_resume()")
            _until(lambda: _caught_up(follower, target))
            if _snapshot(follower) != expected:
                raise Refused("incomplete replay")

    # The test runner is the sole process supervisor. No other writers
    # exist. Confirm local shutdown independently before asking for promotion.
    _run("pg_ctl", "-D", str(primary), "-m", "fast", "-w", "stop")
    _run("pg_ctl", "-D", str(primary), "status", expected=3)
    with _db(replica) as follower:
        if not _caught_up(follower, target) or _snapshot(follower) != expected:
            raise Refused("unverified handoff")
        if follower.execute("SELECT pg_promote(true,30)").fetchone() != (True,):
            raise Refused("promotion failed")
    with _db(replica) as promoted:
        if promoted.execute("SELECT pg_is_in_recovery()").fetchone() != (False,):
            raise Refused("promotion unconfirmed")
        if _snapshot(promoted) != expected:
            raise Refused("promotion changed approved state")
        try:
            Fence.acquire(promoted)
        except Refused:
            pass
        else:
            raise AssertionError("promotion bypassed interrupted policy change")
    _run("pg_ctl", "-D", str(replica), "-m", "fast", "-w", "stop")
    print(
        "PostgreSQL controlled handoff verified against physical replay, "
        "primary shutdown, retained approvals and disabled publication"
    )
