"""Repeat the Darwin release pressure test in fresh child processes."""

import csv
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

FIELDS = [
    "mode",
    "lanes",
    "repeat",
    "setup_ns",
    "warm_ns",
    "window_ns",
    "drain_ns",
    "stop_ns",
    "operations",
    "markers",
    "max_candidate_gap_ns",
    "candidate_p50_ns",
    "candidate_p95_ns",
    "candidate_p99_ns",
    "elapsed_p50_ns",
    "elapsed_p95_ns",
    "elapsed_p99_ns",
    "process_ns",
    "user_us",
    "system_us",
    "peak_rss_bytes",
]
MODES = ("serial", "burst", "round")
WIDTHS = (1, 2, 16)


def measure(binary: Path, mode: str, width: int, repeat: int) -> list[str]:
    """Collect child-only CPU and resident high-water bytes using wait4."""
    panel = f"{mode},{width},{repeat}"
    args = [str(binary), "--exact", "replay::pressure::measured_wave", "--nocapture"]
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as output:
        start = time.monotonic_ns()
        pid = os.posix_spawn(
            str(binary),
            args,
            {**os.environ, "LI_D3_PANEL": panel},
            file_actions=[(os.POSIX_SPAWN_DUP2, output.fileno(), 1)],
        )
        _, status, usage = os.wait4(pid, 0)
        elapsed = time.monotonic_ns() - start
        output.seek(0)
        lines = output.read().splitlines()
    if status != 0 or usage.ru_maxrss <= 0:
        raise RuntimeError(f"Failed panel {panel} with status {status}")
    (row,) = [line for line in lines if line.startswith(f"LI_D3,{panel},")]
    cells = row.split(",")[1:]
    cells.extend(
        str(value)
        for value in (
            elapsed,
            round(usage.ru_utime * 1_000_000),
            round(usage.ru_stime * 1_000_000),
            usage.ru_maxrss,
        )
    )
    if len(cells) != len(FIELDS) or int(cells[8]) != width * 512:
        raise ValueError(f"Incomplete observations for {panel}")
    return cells


def main(binary: Path, out: Path) -> None:
    """Rotate configurations across independent process repetitions."""
    if sys.platform != "darwin" or not binary.is_file():
        raise ValueError("Provide the Darwin collective release test executable")
    configs = [(mode, width) for width in WIDTHS for mode in MODES]
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for repeat in range(1, 6):
            for mode, width in configs:
                writer.writerow(measure(binary, mode, width, repeat))
                stream.flush()
            configs = configs[2:] + configs[:2]
    with out.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for mode, width in configs:
        group = [r for r in rows if r["mode"] == mode and int(r["lanes"]) == width]
        rates = [1e9 * int(r["operations"]) / int(r["window_ns"]) for r in group]
        print(
            mode,
            width,
            round(statistics.median(rates)),
            round(min(rates)),
            round(max(rates)),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
