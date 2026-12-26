#!/usr/bin/env python3
"""Verify the frozen public aggregate files without fetching private records."""

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path("docs/v3/evidence")
PAIR = {"dp", "py", "mep", "esc", "kolchin"}
RAW = "full-population/v1"
FIRST = "endpoint-budget/v1"
SECOND = "endpoint-budget/v2"
LONG = SECOND + "-extended"
COMMON = {"sn", "restaurant", "synthetic", "synthetic-513073"}


def reject(value: str) -> None:
    raise ValueError(value)


def main() -> None:
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    pinned: dict[tuple[str, str], str] = {}
    seen: dict[str, str] = {}
    calibration: dict[tuple[str, str], str] = {}
    definitions: dict[tuple[str, str], str] = {}
    selected = {}
    for line in (ROOT / "candidates.jsonl").read_text().splitlines():
        obj = json.loads(line, parse_constant=reject)
        panel = obj["panel"]
        assert panel not in selected
        selected[panel] = obj["pin"]
        assert obj["possible"] == math.comb(obj["n"], 2)
        assert obj["union"]["recall"] >= 0.95 and obj["union"]["reduction"] >= 0.20
        if panel in {"sn", "restaurant"}:
            assert obj["union"]["misses"] == 0
    assert set(selected) == COMMON
    for line in (ROOT / "fits.jsonl").read_text().splitlines():
        row = json.loads(line, parse_constant=reject)
        panel, study, model = row["panel"], row["study"], row["model"]
        key = (panel, study)
        assert model in PAIR and model not in groups[key]
        groups[key].add(model)
        full = row["full"]
        n = row["n"]
        assert full["n"] == n and full["pairs"] == math.comb(n, 2)
        assert full["graph"] == seen.setdefault(panel, full["graph"])
        if panel in COMMON:
            assert selected[panel] == full["graph"]
        if panel in {"sn", "restaurant"}:
            assert n == 504 and row["positive"] == {"sn": 88, "restaurant": 43}[panel]
        ckey = (panel, SECOND if study == LONG else study)
        assert row["calibration"] == calibration.setdefault(ckey, row["calibration"])
        spec = json.dumps(row["selection"], sort_keys=True)
        assert spec == definitions.setdefault((panel, model), spec)
        settings = [row["budget"], row["background"], row.get("capacity")]
        stages = [full]
        if study != LONG:
            assert row["candidates"]["pin"] == full["graph"]
            assert abs(row["training_prior_rate"] - row["training_base"]) <= 1e-7
            for phase, k in (("before_append", 3 * n // 4), ("after_removal", n - 1)):
                other = row[phase]
                assert other["n"] == k and other["shared_pairs"] == math.comb(k, 2)
                stages.append(other)
        else:
            assert row["decision_stride"] == 16
        b = row["budget"]
        for run in stages:
            assert run["work"] <= b["work"] and run["bytes"] <= b["bytes"]
            assert run["joint_draws"] == b["chains"] * b["draws"]
            assert run["pairs"] == math.comb(run["n"], 2)
            diagnostics = run["split_rhat"]
            assert set(diagnostics) == {"count", "max_size", "log_weight"}
            passed = run["max_gap"] <= 0.10 and all(
                v is not None and v <= 1.05 for v in diagnostics.values()
            )
            assert run["status"] == ("diagnostics_passed" if passed else "unresolved")
            settings.append([run[k] for k in ("graph", "work", "bytes", "pairs")])
        serialized = json.dumps(settings, sort_keys=True)
        assert serialized == pinned.setdefault(key, serialized)
        metrics = row["metrics"]
        assert metrics["draws"] * row.get("decision_stride", 1) == full["joint_draws"]
        prob = metrics["probability"]
        assert prob["valid"] >= 490 and len(prob["ci95"]) == 5
        assert sum(bin_[2] for bin_ in prob["reliability"]) == full["pairs"]
        assert len(prob["risk"]) == 5
        assert set(metrics["decisions"]) == {"MAP", "Binder", "asymmetric", "VI"}
        for action in metrics["decisions"].values():
            if (
                full["status"] != "diagnostics_passed"
                or action["ties"] != 1
                or action["risk"] + 1e-12 >= metrics["defer"]
            ):
                assert action["abstain"]
            if action["ties"] == 1:
                result = action["before_deferral"]
                assert all(
                    k in result
                    for k in (
                        "b3",
                        "ceafe",
                        "lea",
                        "blanc",
                        "pair",
                        "binder",
                        "vi",
                        "false_merge",
                        "false_split",
                        "sample",
                    )
                )
                assert result["tp"] <= min(row["positive"], result["links"])
    required = {(panel, study) for panel in COMMON for study in (RAW, FIRST, SECOND)}
    required.update(
        {("synthetic-812039", FIRST), ("synthetic-930173", SECOND), ("sn", LONG)}
    )
    assert groups.keys() == required and all(v == PAIR for v in groups.values())
    sizes = []
    for line in (ROOT / "scale.txt").read_text().splitlines():
        values = {k: int(v) for k, v in (s.split("=") for s in line.split()[1:])}
        n = values["n"]
        sizes.append(n)
        assert values["edges"] == n - 1 and values["queries"] == 1
        assert values["work"] == 6 * (n * n + 8 * n + 4 * (n - 1) + 2)
        assert values["bytes"] == 4096 + 224 * n + 96 * (n - 1) + 128 + (8 * n + 32) * 4
    assert sizes == [256, 504, 1024, 2048, 4096]
    print(
        "Verified 75 full fits, 140 roster changes, 4 direct-support panels and 5 sparse resource probes"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    main()
