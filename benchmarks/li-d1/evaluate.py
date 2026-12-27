"""Run five paired release processes and retain aggregate qualification evidence."""

import csv
import json
import math
import resource
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from panel import Case, procurement, same, synthetic, worlds

type Scalar = float | str | int
type Metrics = dict[str, Scalar]


@dataclass(frozen=True)
class Result:
    """One opaque action, component pair probabilities and draw counts."""

    case: Case
    action: str
    probabilities: tuple[float, ...]
    hits: tuple[int, ...]
    times: tuple[int, ...]


def verify(row: Result) -> None:
    """Compare every solver pair and decision with independent label enumeration."""
    n = len(row.case.labels)
    noise = not row.case.panel.startswith("sn")
    support = sorted({s[:n] for s in worlds() if noise or "N" not in s})
    weights: dict[str, float] = {}
    for state in support:
        events = ([v == "N" for v in state] if noise else []) + [
            same(x, y) for x, y in combinations(state, 2)
        ]
        weights[state] = math.prod(
            p if flag else 1 - p
            for flag, p in zip(events, row.case.scores, strict=True)
        )
    total = sum(weights.values())
    best = max(weights, key=weights.__getitem__)
    expected = best if weights[best] / total > 0.5 + 1e-10 else "x" * n
    if row.action != expected:
        raise ValueError("action mismatch")
    for (i, j), p, hits in zip(
        combinations(range(n), 2), row.probabilities, row.hits, strict=True
    ):
        target = sum(w for s, w in weights.items() if same(s[i], s[j])) / total
        if abs(target - p) > 1e-12 or not 0 <= hits <= 32:
            raise ValueError("law mismatch")


def ratio(a: float, b: float) -> Scalar:
    """Keep empty denominators explicit."""
    return a / b if b else "NA"


def summarize(rows: list[Result]) -> tuple[Metrics, list[list[Scalar]]]:
    """Score every pair in the real holdout and each independent synthetic group."""
    real = rows[0].case.panel.startswith("sn")
    tp = fp = fn = positives = noise_tp = noise_fp = noise_fn = accepted = errors = (
        size
    ) = 0
    brier = loss = draw_error = 0.0
    count = 0
    precision: list[float] = []
    recall: list[float] = []
    reliability = [[0.0, 0.0, 0.0] for _ in range(10)]
    truths: Counter[str] = Counter(v for r in rows for v in r.case.labels)
    for row in rows:
        labels = row.case.labels
        decided = "x" not in row.action
        size += len(labels)
        accepted += int(decided)
        wrong = False
        for i, (truth, guess) in enumerate(zip(labels, row.action, strict=True)):
            noise_tp += int(truth == guess == "N")
            noise_fp += int(truth != "N" and guess == "N")
            noise_fn += int(truth == "N" and guess != "N")
            wrong |= (truth == "N") != (guess == "N")
            actual = {j for j, v in enumerate(labels) if j == i or same(truth, v)}
            predicted = {
                j for j, v in enumerate(row.action) if j == i or same(guess, v)
            }
            overlap = len(actual & predicted)
            precision.append(overlap / len(predicted))
            recall.append(overlap / (truths[truth] if real else len(actual)))
        for (i, j), p, hits in zip(
            combinations(range(len(labels)), 2),
            row.probabilities,
            row.hits,
            strict=True,
        ):
            actual_pair = same(labels[i], labels[j])
            predicted_pair = same(row.action[i], row.action[j])
            positives += int(actual_pair)
            tp += int(actual_pair and predicted_pair)
            fp += int(not actual_pair and predicted_pair)
            fn += int(actual_pair and not predicted_pair)
            wrong |= actual_pair != predicted_pair
            brier += (p - int(actual_pair)) ** 2
            loss -= math.log(p if actual_pair else 1 - p)
            draw_error += abs(hits / 32 - p)
            bucket = reliability[min(int(10 * p), 9)]
            bucket[0] += 1
            bucket[1] += p
            bucket[2] += int(actual_pair)
            count += 1
        errors += int(wrong and decided)
    all_positive = sum(math.comb(n, 2) for n in truths.values()) if real else positives
    blocked = all_positive - positives
    all_pairs = math.comb(size, 2) if real else count
    fn += blocked
    p3, r3 = mean(precision), mean(recall)
    metrics: Metrics = {
        "groups": len(rows),
        "records": size,
        "accepted": accepted,
        "wrong": errors,
        "coverage": accepted / len(rows),
        "selective_risk": ratio(errors, accepted),
        "eligible": all_pairs,
        "retained": count,
        "blocked_positive": blocked,
        "gate_recall": ratio(positives, all_positive),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "b3_precision": p3,
        "b3_recall": r3,
        "b3_f1": 2 * p3 * r3 / (p3 + r3),
        "noise_tp": noise_tp,
        "noise_fp": noise_fp,
        "noise_fn": noise_fn,
        "noise_f1": ratio(2 * noise_tp, 2 * noise_tp + noise_fp + noise_fn),
        "brier": (brier + blocked) / all_pairs,
        "logloss": "inf" if blocked else loss / all_pairs,
        "local_brier": brier / count,
        "local_logloss": loss / count,
        "draws_mae": draw_error / count,
    }
    bins: list[list[Scalar]] = [
        [k, int(n), ratio(pred, n), ratio(obs, n)]
        for k, (n, pred, obs) in enumerate(reliability)
    ]
    return metrics, bins


def quantiles(data: list[int]) -> list[int]:
    """Return nearest-rank p50, p95 and p99."""
    ordered = sorted(data)
    return [ordered[math.ceil(len(data) * q) - 1] for q in (0.50, 0.95, 0.99)]


def execute(exe: Path, cases: list[Case]) -> tuple[list[Result], Metrics]:
    """Launch a process with no archive path, reference labels or fitted state."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    payload = "\n".join(c.line() for c in cases) + "\n"
    start = time.perf_counter_ns()
    launched = time.time_ns()
    run = subprocess.run(
        ["/usr/bin/time", "-l", str(exe), "qualification_panel", "--nocapture"],
        input=payload,
        text=True,
        env={"LI_D1_PANEL": "1"},
        capture_output=True,
        timeout=120,
        check=True,
    )
    elapsed = time.perf_counter_ns() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    phases = next(
        line for line in run.stderr.splitlines() if line.startswith("LI-PHASE,")
    )
    entry, setup, warmup, stream = map(int, phases.split(",")[1:])
    rss = next(
        int(line.split()[0])
        for line in run.stderr.splitlines()
        if "maximum resident set size" in line
    )
    records: list[Result] = []
    for line in run.stdout.splitlines():
        if not line.startswith("LI-D1,"):
            continue
        fields = line.split(",")
        index = int(fields[1])
        if index != len(records):
            raise ValueError("order")
        case = cases[index]
        k = math.comb(len(case.labels), 2)
        row = Result(
            case,
            fields[7],
            tuple(map(float, fields[8 : 8 + k])),
            tuple(map(int, fields[8 + k :])),
            tuple(map(int, fields[2:7])),
        )
        verify(row)
        records.append(row)
    if len(records) != len(cases):
        raise ValueError("incomplete")
    return records, {
        "wall_ns": elapsed,
        "launch_ns": entry - launched,
        "setup_ns": setup,
        "warmup_ns": warmup,
        "stream_ns": stream,
        "peak_rss_bytes": rss,
        "user_s": after.ru_utime - before.ru_utime,
        "system_s": after.ru_stime - before.ru_stime,
        "child_rss_high_water": after.ru_maxrss,
        "groups_per_s": 1e9 * len(cases) / elapsed,
    }


def run(archive: Path, exe: Path, output: Path) -> None:
    """Keep raw timings per group and counts by panel and seed."""
    output.mkdir(exist_ok=False)
    real = procurement(archive)
    history: list[Metrics] = []
    summaries: dict[str, list[Metrics]] = {}
    with (
        (output / "times.csv").open("w") as data,
        (output / "reliability.csv").open("w") as bins,
    ):
        raw = csv.writer(data, lineterminator="\n")
        reliability = csv.writer(bins, lineterminator="\n")
        raw.writerow(
            [
                "seed",
                "panel",
                "index",
                "admit_ns",
                "cold_ns",
                "refresh_ns",
                "draw_ns",
                "verify_ns",
            ]
        )
        reliability.writerow(
            ["seed", "panel", "decile", "count", "predicted", "observed"]
        )
        for seed in range(101, 106):
            cases = real + synthetic(seed)
            records, process = execute(exe, cases)
            history.append(process)
            for i, row in enumerate(records):
                raw.writerow([seed, row.case.panel, i, *row.times])
            for panel in sorted({c.panel for c in cases}):
                metrics, buckets = summarize(
                    [row for row in records if row.case.panel == panel]
                )
                summaries.setdefault(panel, []).append(metrics)
                for bucket in buckets:
                    reliability.writerow([seed, panel, *bucket])
            print(seed, process)
    interval: dict[str, list[float]] = {}
    for field in ("f1", "b3_f1", "local_brier", "local_logloss", "draws_mae"):
        for panel, rows in summaries.items():
            if panel.startswith("sn"):
                continue
            values = [float(row[field]) for row in rows]
            radius = 2.776 * stdev(values) / math.sqrt(5)
            interval[panel + "_" + field] = [
                mean(values),
                mean(values) - radius,
                mean(values) + radius,
            ]
    with (output / "times.csv").open() as source:
        series = list(csv.reader(source))[1:]
    timing = {
        field: quantiles([int(row[i + 3]) for row in series])
        for i, field in enumerate(("admit", "cold", "refresh", "draw", "verify"))
    }
    for panel in ("sn_name", "sn_fused"):
        print(panel, summaries[panel][0])
    print(timing, interval)
    (output / "summary.json").write_text(
        json.dumps(
            {
                "processes": history,
                "metrics": summaries,
                "ns": timing,
                "synthetic_intervals": interval,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]).resolve(), Path(sys.argv[3]))
