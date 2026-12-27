"""End-to-end sparse workload. Counts are fixed before posterior sampling."""

import json
import os
import platform
import random
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

from .methods import PRIORS, solve
from .posterior import diagnose

N = 4096
M = 200000
F = 16
SEED = 20261227


def guest_ram(mapping: str) -> int | None:
    """Read x86 Firecracker guest capacity, including the reserved low-memory gap.

    Count the low 3 GiB aperture and the high RAM extent. Exclude the PCI hole
    between 3 and 4 GiB. Never infer capacity from available application memory.
    """
    ranges = [
        s.split(" : ")[0] for s in mapping.splitlines() if s.endswith(" : System RAM")
    ]
    if len(ranges) != 3 or ranges[:2] != ["00001000-0009fbff", "00100000-bfffffff"]:
        return None
    high, _, end = ranges[2].partition("-")
    if (
        high != "100000000"
        or not 9 <= len(end) <= 16
        or any(c not in "0123456789abcdef" for c in end)
    ):
        return None
    return (3 << 30) + int(end, 16) + 1 - (4 << 30)


def limits() -> dict:
    """Distinguish a scheduler request from verifiable isolation."""

    def read(name: str) -> str:
        try:
            return Path("/sys/fs/cgroup", name).read_text().strip()
        except OSError:
            return "unknown"

    cpu, memory = read("cpu.max"), read("memory.max")
    parts = cpu.split()
    cores = (
        int(parts[0]) / int(parts[1])
        if len(parts) == 2 and all(s.isdigit() for s in parts) and int(parts[1])
        else None
    )
    ram = int(memory) if memory.isdigit() else None
    affinity = len(os.sched_getaffinity(0))
    try:
        physical = guest_ram(Path("/proc/iomem").read_text())
    except OSError:
        physical = None
    online = os.cpu_count()
    vm = (
        physical == 32 << 30
        and affinity == online == 8
        and (cores is None or cores >= 8)
        and (ram is None or ram >= 32 << 30)
    )
    return {
        "platform": platform.machine(),
        "kernel": platform.release(),
        "cpus": affinity,
        "cpu_max": cpu,
        "memory_max": memory,
        "quota": cores,
        "ram_bytes": ram,
        "online": online,
        "guest_physical_bytes": physical,
        "reference_cores": 8,
        "reference_ram": 32 << 30,
        "verified": vm,
    }


def sample(n: int = N) -> tuple[list[dict], dict]:
    """Finite trajectories with common source-quality failures and MCAR."""
    rng = random.Random(SEED)
    values = [[(h >> (j % 3)) & 1 for j in range(F)] for h in range(8)]

    def render(seq):
        return [None if x is None else {"Category": x} for x in seq]

    states = [{"versions": [{"since": 0, "fields": render(row)}]} for row in values]
    sources = [
        {
            "bad": 0.02 * s,
            "stale": 0.0,
            "error": [0.1 + 0.01 * s] * F,
            "absence": [0.05] * F,
        }
        for s in range(F)
    ]
    rows = []
    for i in range(n // 2):
        latent = rng.choice(values)
        for j in range(2):
            s = (i + j) % F
            good = rng.random() >= sources[s]["bad"]
            e = sources[s]["error"][0]
            p = e if good else (1 + e) / 2
            fields = [
                None
                if rng.random() < 0.05
                else rng.randrange(2)
                if rng.random() < p
                else x
                for x in latent
            ]
            rows.append(
                {"source": s, "document": 0, "time": j, "fields": render(fields)}
            )
    rng.shuffle(rows)
    schema = [
        {"kind": {"Category": {"mass": [0.5, 0.5]}}, "mask": {"Mcar": {"absent": 0.05}}}
    ] * F
    return rows, {
        "classes": [0, 0, 0, 0, 1, 1, 1, 1],
        "states": states,
        "observations": {"schema": schema, "rows": rows},
        "scenarios": [
            {
                "prior": [0.125] * 8,
                "weight": 1.0,
                "channel_scenario": {"sources": sources, "documents": [0.0]},
            }
        ],
    }


def guides(rows: list[dict], maximum: int = M) -> list[tuple[int, int]]:
    """Index the first three observed fields, stop at a fixed storage budget."""
    postings = defaultdict(list)
    for i, r in enumerate(rows):
        triple = r["fields"][:3]
        if all(x is not None for x in triple):
            postings[tuple(x["Category"] for x in triple)].append(i)
    pairs = []
    for group in postings.values():
        for j, i in enumerate(group):
            for k in group[j + 1 :]:
                pairs.append((i, k))
                if len(pairs) == maximum:
                    return sorted(pairs)
    raise ValueError("insufficient guide density")


def usage() -> dict:
    """Linux accounting for this process including Rust and Python copies."""
    u = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "cpu_seconds": u.ru_utime + u.ru_stime,
        "max_rss_kib": u.ru_maxrss,
        "input_blocks": u.ru_inblock,
        "output_blocks": u.ru_oublock,
        "io": {
            k: int(v)
            for line in Path("/proc/self/io").read_text().splitlines()
            for k, v in [line.split(": ")]
        },
    }


def main() -> None:
    """Measure all stages separately and retain every diagnostic failure."""
    n = int(sys.argv[1]) if len(sys.argv) == 2 else N
    if n not in (504, 864, N) or len(sys.argv) > 2:
        raise ValueError("unknown scale")
    maximum = M if n == N else 8000
    start = time.perf_counter()
    worker = limits()
    rows, projection = sample(n)
    prepared = time.perf_counter()
    edges = guides(rows, maximum)
    queries = edges[:: maximum // 16]
    budget = {
        "chains": 4,
        "burn": 512,
        "draws": 1024,
        "seed": SEED,
        "bytes": 536870912,
        "work": 100_000_000_000,
    }
    indexed = time.perf_counter()
    request = {
        "method": "indexed_collapsed",
        "budget": budget,
        "selection": {"profile": "custom_partition_model", "prior": PRIORS[2]},
        "guides": edges,
        "queries": queries,
        "projection": projection,
    }
    report = solve(request)
    inferred = time.perf_counter()
    assert len(report["worlds"]) == 4096 and len(report["probabilities"]) == 16
    result = diagnose(report, queries, 4, list(range(4)), list(range(4, 16)))
    elapsed = time.perf_counter() - start
    stats = usage()
    print(
        json.dumps(
            {
                "worker": worker,
                "budget": budget,
                "n": len(rows),
                "fields": F,
                "sources": F,
                "guides": len(edges),
                "queries": len(queries),
                "draws": len(report["worlds"]),
                "diagnostics": result,
                "seconds": {
                    "prepare": prepared - start,
                    "index": indexed - prepared,
                    "inference_and_codec": inferred - indexed,
                    "diagnose": elapsed - (inferred - start),
                    "total": elapsed,
                },
                "usage": stats,
                "reservation": [report["work"], report["bytes"]],
                "standard_completed": n != N and len(report["worlds"]) == 4096,
                "reference_pass": bool(
                    n == N
                    and worker["verified"]
                    and elapsed <= 1800
                    and stats["max_rss_kib"] <= 16 << 20
                ),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
