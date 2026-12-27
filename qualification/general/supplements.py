#!/usr/bin/env python3
"""Check the supplement snapshots, gate denominators and negative decisions."""

import hashlib
import json
from pathlib import Path

ROOT = Path("docs/general/supplements")
PANELS = ("sn", "restaurant", "cora", "abt_buy", "amazon_google", "dblp_acm")
MATRIX = "1ce66801bfc096d502c4d68508fe69b0675b8bc6"
RESCUE = "a803f1686e2f3c39d5c23bd3a9be5f9f4e3c13e5"


def require(condition: bool, key: str) -> None:
    if not condition:
        raise ValueError(f"inconsistent aggregate at {key}")


def reject(value: str) -> None:
    raise ValueError(value)


def snapshot() -> dict:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    reports = {}
    for commit, targets, count in (
        (
            MATRIX,
            {"population_candidates", "design_2", "design_6"}
            | {"literal_" + name for name in PANELS},
            94,
        ),
        (RESCUE, {"rescue_names", "rescue_fields"}, 4),
    ):
        entry = manifest[commit[:7]]
        require(
            entry["commit"] == commit
            and entry["test_cache"] is False
            and entry["passed"] == count
            and set(entry["sha256"]) == targets,
            commit,
        )
        for key in targets:
            data = (ROOT / (key + ".jsonl")).read_bytes()
            require(hashlib.sha256(data).hexdigest() == entry["sha256"][key], key)
            rows = [
                json.loads(line, parse_constant=reject) for line in data.splitlines()
            ]
            if key == "population_candidates":
                require(len(rows) == 4, key)
                reports[key] = {row["panel"]: row for row in rows}
            else:
                require(len(rows) == 1, key)
                row = rows[0]
                require(
                    row["eligible"] is False
                    and row["abstain"] is True
                    and row["publication"] is False,
                    key,
                )
                reports[key] = row
    return reports


def design(data: dict) -> None:
    for k in (2, 6):
        key = "design_" + str(k)
        r = data[key]
        require(
            r["protocol"] == "D1"
            and r["scenario"] == k
            and r["replicates"] == 1000
            and r["resamples"] == 2000
            and r["pairs_per_roster"] == 28
            and r["cross_per_roster"] == 16
            and r["bijections"] == 24
            and r["worlds"] == 4140
            and 0 <= r["max_error"] < 1e-10,
            key,
        )
        for kind in ("expected", "realized"):
            report = r["all_pairs"][kind]
            loss = report["loss"]
            for prior in ("general", "matched"):
                gain = 1 - loss[prior + "_v2"] / loss[prior + "_v1"]
                require(
                    abs(report["contrasts"][prior]["gain"] - gain) < 1e-10
                    and gain < 0.1,
                    key,
                )
            if kind == "expected":
                require(min(loss.values()) == loss["matched_v2"], key)
        require(
            all(
                v["n"] == 16000 and v["positive"] == 4000
                for v in r["cross_source"].values()
            ),
            key,
        )


def literal(data: dict) -> None:
    for name in PANELS:
        key = "literal_" + name
        r = data[key]
        require(r["protocol"] == "L1" and r["dataset"].replace("-", "_") == name, key)
        for method in ("urn", "iid", "v1", "v2"):
            diag = r["diagnostics"][method]
            binary = diag["binary_and_structure"]
            score = r["scores"][method + "_conditional"]
            require(
                binary["status"] == "indeterminate"
                and binary["publication"] is False
                and binary["unmonitored"] == score["n"] - 32
                and score["risk_coverage"][-1][1] == 0,
                key,
            )
            if method != "v1":
                require(diag["conditional_sides"]["checked"] == 64, key)
        require(
            r["scores"]["urn_empirical"]["log_loss"] == "infinite"
            and r["conditional_differences"]["urn_conditional_minus_empirical"][
                "log_loss"
            ]["interval"]
            is None
            and r["diagnostics"]["urn"]["binary_and_structure"]["conditional_gap"]
            > 0.99999,
            key,
        )


def retrieval(data: dict) -> None:
    names = data["rescue_names"]["results"]
    fixed = names["reused"]
    require(
        set(fixed) == set(data["population_candidates"]) and len(fixed) == 4, "fixed"
    )
    for key, panel in fixed.items():
        union = data["population_candidates"][key]["union"]
        base = panel["metrics"]["base"]
        other = panel["metrics"]["rescued"]
        require(
            union["candidates"] == base["count"]
            and union["misses"] == base["misses"]
            and base["recall_failed"] == (key.startswith("synthetic"))
            and base["reduction_failed"] is False
            and other["count"] - base["count"] == panel["extra"]
            and other["hits"] >= base["hits"],
            key,
        )
    categorical = data["rescue_fields"]["results"]
    require(set(categorical) == {str(i) for i in range(1, 17)}, "scenarios")
    for key, results in {
        **categorical,
        "pairs": names["pairs"],
        "triples": names["triples"],
    }.items():
        metrics = results["metrics"]
        base, rescue = metrics["base"], metrics["rescued"]
        require(
            results["replicates"] == 100
            and results["additional_comparisons"] >= 0
            and results["recovered_links"] == base["misses"] - rescue["misses"] >= 0,
            key,
        )
        for measure in metrics.values():
            failures = measure["below_recall"]
            require(
                len(failures) == len(set(failures))
                and all(0 <= i < 100 for i in failures)
                and bool(failures) == (measure["min_recall"] < 0.98),
                key,
            )
        if key in categorical:
            design = metrics["design"]
            require(
                design["misses"] == rescue["misses"]
                and design["below_recall"] == rescue["below_recall"]
                and design["total_candidates"]
                <= results["admissible"]
                <= results["possible"]
                and 0 <= results["fallback"] <= results["unpruned"] <= 100,
                key,
            )


if __name__ == "__main__":
    reports = snapshot()
    design(reports)
    literal(reports)
    retrieval(reports)
