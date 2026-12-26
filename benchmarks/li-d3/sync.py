"""Measure L/2.2 file sync and terminal replay in five Darwin processes."""

import csv
import os
import sys
import tempfile
import time
from pathlib import Path


def main(binary: Path, destination: Path) -> None:
    """Capture each operation and process-wide accounting without payloads."""
    if sys.platform != "darwin" or not binary.is_file():
        raise ValueError(
            "Provide the Darwin collective release test executable"
        )
    test = "replay::file::resolution::sync_then_restart_panel"
    args = [str(binary), "--exact", test, "--nocapture"]
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "repeat",
                "file",
                "phase",
                "open_ns",
                "stop_ns",
                "bytes",
                *(f"op_{i}_ns" for i in range(1, 9)),
                "process_wall_ns",
                "process_cpu_us",
                "process_peak_rss_bytes",
            ]
        )
        for repeat in range(1, 6):
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as output:
                start = time.monotonic_ns()
                pid = os.posix_spawn(
                    str(binary),
                    args,
                    {**os.environ, "LI_D3_SYNC": "8x8"},
                    file_actions=[(os.POSIX_SPAWN_DUP2, output.fileno(), 1)],
                )
                _, status, usage = os.wait4(pid, 0)
                wall = time.monotonic_ns() - start
                output.seek(0)
                rows = [
                    line.strip().split(",")[1:]
                    for line in output
                    if line.startswith("LI_D3_SYNC,")
                ]
            expected = [
                (str(index), phase)
                for index in range(1, 9)
                for phase in ("fresh", "reopened")
            ]
            if status or [(r[0], r[1]) for r in rows] != expected:
                raise RuntimeError(f"Incomplete sync panel {repeat}")
            cpu = round((usage.ru_utime + usage.ru_stime) * 1_000_000)
            for row in rows:
                if len(row) != 13 or min(map(int, row[2:])) <= 0:
                    raise ValueError("Invalid sample")
                writer.writerow([repeat, *row, wall, cpu, usage.ru_maxrss])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
