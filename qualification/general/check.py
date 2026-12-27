#!/usr/bin/env python3
"""Verify the frozen research snapshot including its negative conclusions."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path("docs/general/evidence")
SAMPLES = {f"simulation_{i}" for i in range(1, 17)}
PUBLIC = {
    "public_" + s
    for s in (
        "sn",
        "restaurant",
        "cora",
        "abt_buy",
        "amazon_google",
        "dblp_acm",
        "dblp_scholar",
    )
}
SCALE = {
    504: "general_standard_504",
    864: "general_standard_864",
    4096: "general_large",
}
REQUIRED = (
    SAMPLES
    | PUBLIC
    | set(SCALE.values())
    | {"general_oracle", "general_methods", "magellan_catalogue", "general_mannheim"}
)


def require(ok: bool, key: str) -> None:
    if not ok:
        raise ValueError(f"inconsistent aggregate at {key}")


def reject(value: str) -> None:
    raise ValueError(value)


def snapshot() -> dict:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    require(
        manifest["commit"] == "776d0455370d1cf39c0523779c71b069f10c6747"
        and manifest["test_cache"] is False,
        "source",
    )
    require(set(manifest["sha256"]) == REQUIRED, "target set")
    reports = {}
    for key in sorted(REQUIRED):
        data = (ROOT / (key + ".jsonl")).read_bytes()
        require(hashlib.sha256(data).hexdigest() == manifest["sha256"][key], key)
        rows = [json.loads(line, parse_constant=reject) for line in data.splitlines()]
        require(
            len(rows) == {"magellan_catalogue": 9, "general_mannheim": 4}.get(key, 1),
            key,
        )
        reports[key] = rows if len(rows) > 1 else rows[0]
    return reports


def synthetic(data: dict) -> None:
    for i in range(1, 17):
        key = f"simulation_{i}"
        r = data[key]
        require(
            r["scenario"] == i
            and r["replicates"] == 100
            and r["publication"] is False
            and not r["failures"],
            key,
        )
        pairs = r["replicate_losses_v1_v2"]
        require(len(pairs) == 100 and r["panel"]["replicates"] == 100, key)
        first, second = map(math.fsum, zip(*pairs, strict=True))
        gain = 1 - second / first
        require(abs(gain - r["log_loss"]["relative_gain"]) < 1e-10, key)
        if i in (2, 6):
            require((gain >= 0.1) == r["meets_10_percent"] == (i == 2), key)
        b = r["exact"]["v2"]["binder"]
        require(
            b["unique"] + b["tied"] == 100
            and b["advisory_action_curve"][-1]["coverage"] == b["unique"] / 100,
            key,
        )
    audit = data["simulation_2"]["M4"]
    require(
        audit == data["simulation_7"]["M4"]
        and audit["passed"]
        and audit["median_standardized_bias"] < 0.15,
        "audit",
    )
    require(
        all(0.9 <= v["coverage"] <= 0.98 for v in audit["contrasts"].values()),
        "coverage",
    )
    require(data["simulation_10"]["sensitivity"]["identified"] is False, "MNAR")
    require(
        {
            i
            for i in range(1, 17)
            if data[f"simulation_{i}"]["panel"]["mean_recall"] < 0.98
        }
        == {5, 6, 7, 8, 11, 13},
        "candidate failures",
    )


def inference(data: dict) -> None:
    exact = data["general_oracle"]
    require(
        exact["cases"] == 35
        and exact["max_rows"] == 8
        and 0 <= exact["max_error"] < 1e-10,
        "exact",
    )
    studies = data["general_methods"]["comparisons"]
    require(
        len(studies) == 5
        and len({json.dumps(x["prior"], sort_keys=True) for x in studies}) == 5,
        "prior set",
    )
    for study in studies:
        results = study["results"]
        require(
            set(results)
            == {"auxiliary", "partial", "collapsed", "uniform_split", "guided_split"},
            "methods",
        )
        for key, v in results.items():
            require(
                v["status"] == "indeterminate"
                and v["publication"] is False
                and v["failed_traces"] > 0,
                key,
            )
            require(
                len(v["decisions"]) == 6 and all(d["abstain"] for d in v["decisions"]),
                key,
            )
            require(
                any(
                    "high" in t.get("components", []) for t in v["diagnostics"].values()
                ),
                key,
            )
    for n, key in SCALE.items():
        r = data[key]
        b = r["budget"]
        require(
            r["n"] == n
            and r["draws"] == 4096
            and (b["chains"], b["burn"], b["draws"]) == (4, 512, 1024),
            key,
        )
        require(
            r["guides"] == (200000 if n == 4096 else 8000) and r["queries"] == 16, key
        )
        w = r["worker"]
        require(
            w["online"] == w["cpus"] == 8
            and w["guest_physical_bytes"] == 32 << 30
            and w["verified"],
            key,
        )
        require(r["diagnostics"]["publication"] is False, key)
        if n == 4096:
            require(
                r["reference_pass"]
                == (
                    r["seconds"]["total"] <= 1800
                    and r["usage"]["max_rss_kib"] <= 16 << 20
                ),
                key,
            )


def public(data: dict) -> None:
    for key in PUBLIC:
        r = data[key]
        require(not r["publication"] and r["status"] == "indeterminate", key)
        t = r["retrieval"]
        if key == "public_dblp_scholar":
            require(
                t["n"] == 66879
                and t["scored"] == t["candidates"] < 1000000
                and t["recall"] >= 0.99
                and t["reduction"] >= 0.99,
                key,
            )
            require(
                r["worker"]["verified"] and r["cost_passed"] and "posterior" not in r,
                key,
            )
            continue
        p = r["posterior"]
        require(
            p["abstain"]
            and not p["eligible"]
            and not p["checks"]["all_queries_monitored"],
            key,
        )
        require(
            p["risk_bound_95"] is None and p["independent_risk_validations"] == 0, key
        )
        require(set(p["scores"]) == {"prevalence", "v1", "v2", "splink"}, key)
        for version in ("v1", "v2"):
            require(all(d["abstain"] for d in p["details"][version]["decisions"]), key)
    require(not data["public_restaurant"]["retrieval"]["passed"], "Restaurant")
    for r in data["general_mannheim"]:
        p = r["posterior"]
        require(
            not p["eligible"]
            and (
                p.get("reason") == "insufficient_disjoint_pairs"
                or p["details"]["v2"]["reason"] == "unverified_training_groups"
            ),
            "Mannheim",
        )
    require(len({x["edition"] for x in data["magellan_catalogue"]}) == 9, "Magellan")
    for x in data["magellan_catalogue"]:
        require(
            not x["publication"]
            and not x["retrieval"]["passed"]
            and x["retrieval"]["hits"] + x["retrieval"]["misses"] == x["positive"],
            "Magellan",
        )


if __name__ == "__main__":
    reports = snapshot()
    synthetic(reports)
    inference(reports)
    public(reports)
    print(
        "Frozen aggregates verified. Statistical acceptance withheld. No publication."
    )
