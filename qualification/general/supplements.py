#!/usr/bin/env python3
"""Check the supplement snapshots, gate denominators and negative decisions."""

import hashlib
import json
import math
from itertools import pairwise, product
from pathlib import Path

ROOT = Path("docs/general/supplements")
PANELS = ("sn", "restaurant", "cora", "abt_buy", "amazon_google", "dblp_acm")
RESEATING = "af9f8e3d817b00142353576f91cba3f8cb2e3e11"
POPULATION_TRUTH = "67e45c25f5396c89bace227dad43edb062fb140c"
AUDITS = "fa99de1a2e7e9119d614be93a4bec5617a7fb1ab"
SET_TRUTH = "6154352ee7390effb9621a93da8d5175e8680d83"
TRANSFER = "0503a1a85c612828b9a91f8b44e9876992f1b3f1"
CONTINUOUS = "e3eb0a544b496ec8eaa8a26f9ed2151533fe0333"
RESOLUTION = "4556753afc9b357765b50be054a28a9fb0917a58"
NESTED = "418c0610bcdf85069b48d4d7edecc728d3dbc3aa"
KEY = "7d8d2a7c6ea8e734dc97952f3749b05438a78ea9"
KEY_PANELS = {"key_original_" + n for n in PANELS} | {
    "key_" + f + "_" + n for f in ("additional", "third") for n in PANELS[3:]
}
NESTED_PANELS = {k.replace("key_", "nested_", 1) for k in KEY_PANELS}
RESOLUTION_PANELS = {k.replace("nested_", "resolution_", 1) for k in NESTED_PANELS}
TRANSFER_PANELS = {
    k.replace("resolution_", "transfer_", 1) for k in RESOLUTION_PANELS
} | {"transfer_fourth_" + k for k in PANELS[3:]}
COLLISION = "999e5d130a25c4168434eb059ed313308ed21ada"
INDEPENDENT = "c2555fd8214e348a8a054b0c90d80fe0d4d0c43d"
MATRIX = "1ce66801bfc096d502c4d68508fe69b0675b8bc6"
RESCUE = "a803f1686e2f3c39d5c23bd3a9be5f9f4e3c13e5"
GROUP = "4479fbb72553fe80c0870c32607c638910b169a3"
RECOVERY = "9c149e12b1d1880e13e5bf9d202d43fd3d1e34fb"
EXTENSION = "4c80cb08f46d840a6c462b51dde37e467bd43065"
ORBIT = "3b650d50a5e1fe76ee33da29a6b8227541d774d6"
CONDITIONAL = "a14f63bc74cc9ab6d8213ac69d5eea6309cfe799"
FITTED = "5b6ebfccf3fb21d614bdc229e27eff86022cb950"
TOKEN = "45cc03b1a0b24dd79fd1b70f28bf92cfafadabe7"
FOREST = "674d2dc5d76988ea5c1a1b3889d8e60c6dad8636"

LEARNING = "ca955dc3e9d16ccc9a9c4828bb2aab7ebc4c7096"

SUBSET = "a90266df16ad6f2845b16627b2ddc108246d46c7"
SAMPLE_RISK = "70ba0a8103dd03d67666e7f574848699c8c4054f"
PAIR = "a0d356f3f4df2e90d84f896c401cee90dee16bf0"
EXHAUSTIVE = "04a960242449a652e801e355af8a9ca848e85df2"


def require(condition: bool, key: str) -> None:
    if not condition:
        raise ValueError(f"inconsistent aggregate at {key}")


def reject(value: str) -> None:
    raise ValueError(value)


def snapshot() -> dict:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    require(
        set(manifest)
        == {
            c[:7]
            for c in (
                MATRIX,
                INDEPENDENT,
                KEY,
                NESTED,
                RESOLUTION,
                POPULATION_TRUTH,
                RESEATING,
                AUDITS,
                SET_TRUTH,
                TRANSFER,
                CONTINUOUS,
                COLLISION,
                RESCUE,
                GROUP,
                RECOVERY,
                EXTENSION,
                ORBIT,
                FOREST,
                TOKEN,
                CONDITIONAL,
                FITTED,
                LEARNING,
                SUBSET,
                EXHAUSTIVE,
                PAIR,
                SAMPLE_RISK,
            )
        },
        "manifest",
    )
    reports = {}
    for commit, targets, count in (
        (
            MATRIX,
            {"population_candidates", "design_2", "design_6"}
            | {"literal_" + name for name in PANELS},
            94,
        ),
        (
            INDEPENDENT,
            {
                "general_independent_oracle",
                "independent_dp",
                "independent_mep",
                "independent_504",
                "independent_864",
                "independent_4096",
            },
            9,
        ),
        (
            SET_TRUTH,
            {
                "general_truth_oracle",
                "general_truth_comparison",
                "truth_scale_504",
                "truth_scale_864",
                "truth_scale_4096",
            },
            9,
        ),
        (AUDITS, {"general_truth_recovery", "general_truth_transfer"}, 7),
        (
            RESEATING,
            {"general_truth_reseat_oracle"}
            | {
                f"truth_reseating_{n}_{arm}"
                for n in (504, 864, 4096)
                for arm in ("mep", "dp")
            },
            9,
        ),
        (
            POPULATION_TRUTH,
            {
                "truth_population_504_mep",
                "truth_population_504_dp",
                "truth_population_864_mep",
                "truth_population_864_dp",
                "truth_population_4096_mep",
                "truth_population_4096_dp",
            },
            9,
        ),
        (TRANSFER, TRANSFER_PANELS | {"general_transfer_oracle"}, 19),
        (CONTINUOUS, {"general_continuous_recovery", "general_continuous_oracle"}, 5),
        (
            RESOLUTION,
            RESOLUTION_PANELS
            | {"general_resolution_oracle", "general_resolution_recovery"},
            17,
        ),
        (NESTED, NESTED_PANELS | {"general_nested_oracle"}, 16),
        (KEY, KEY_PANELS | {"general_key_oracle"}, 16),
        (COLLISION, {"general_collision"}, 4),
        (RESCUE, {"rescue_names", "rescue_fields"}, 4),
        (GROUP, {"group_" + name for name in PANELS}, 8),
        (RECOVERY, {"general_recovery"}, 2),
        (EXTENSION, {"general_recovery_extension"}, 3),
        (ORBIT, {"general_orbit"}, 1),
        (SUBSET, {"general_subset_oracle", "general_subset_study"}, 5),
        (SAMPLE_RISK, {"general_sample_risk_oracle", "general_sample_risk_study"}, 5),
        (
            PAIR,
            {"general_pair_oracle", "general_pair_study"}
            | {"pair_" + name for name in PANELS},
            10,
        ),
        (EXHAUSTIVE, {"general_subset_exhaustive"}, 2),
        (LEARNING, {"general_learning_oracle", "general_learning"}, 4),
        (
            CONDITIONAL,
            {"general_conditional_oracle"}
            | {"conditional_original_" + name for name in PANELS}
            | {
                "conditional_" + frame + "_" + name
                for frame in ("additional", "third")
                for name in PANELS[3:]
            },
            19,
        ),
        (
            FITTED,
            {"general_fitted_oracle"}
            | {"fitted_" + name for name in PANELS}
            | {"fitted_new_" + name for name in PANELS[3:]},
            16,
        ),
        (TOKEN, {"general_token_oracle"} | {"token_" + name for name in PANELS}, 18),
        (FOREST, {"forest_" + name for name in PANELS}, 7),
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


def groups(data: dict) -> None:
    totals = {"GG": 0, "FG": 0}
    below = {"GG": 0, "FG": 0}
    queries = 0
    for name in PANELS:
        key = "group_" + name
        r = data[key]
        require(
            r["protocol"] == "G1"
            and r["dataset"].replace("-", "_") == name
            and r["selection"] == data["literal_" + name]["selection"]
            and r["queries"]
            == data["literal_" + name]["scores"]["urn_conditional"]["n"]
            and r["budget"] == data["literal_" + name]["budget"] | {"work": 10**12}
            and r["fg_minus_gg"]["empirical"]["log_loss"]["interval"] is None,
            key,
        )
        queries += r["queries"]
        for arm in totals:
            diag = r["diagnostics"][arm]
            counts = diag["counts"]
            binary = diag["binary_and_structure"]
            require(
                counts["schedule"] == arm
                and 0 < counts["gaps"] <= r["queries"]
                and len(counts["updates"]) == 5
                and all(
                    0 <= c <= u
                    for c, u in zip(counts["changes"], counts["updates"], strict=True)
                )
                and (sum(counts["updates"]) > 0) == (arm == "FG")
                and diag["status"] == binary["status"] == "indeterminate"
                and binary["conditional_gap"] > 0.1
                and binary["unmonitored"] == r["queries"] - 32
                and diag["conditional_sides"]["checked"] == 64
                and r["scores"][arm + "_empirical"]["log_loss"] == "infinite",
                key,
            )
            totals[arm] += counts["gaps"]
            below[arm] += diag["conditional_pairs_below_uniform_step"]
        require(
            all(
                r["diagnostics"]["GG"][k] == r["diagnostics"]["FG"][k]
                for k in ("solver_work", "solver_bytes")
            ),
            key,
        )
    require(
        queries == 451717
        and totals == {"GG": 25771, "FG": 3793}
        and below == {"GG": 1, "FG": 448},
        "G1",
    )


def recovery(data: dict) -> None:
    h1 = data["general_recovery"]
    require(
        h1["protocol"] == "H1"
        and h1["status"] == "indeterminate"
        and h1["replicates"] == 1000
        and h1["shortages"] == 8
        and h1["minimum_accepted"] == 5079
        and all(
            k not in h1
            for k in (
                "parameters",
                "predictive_discrepancy",
                "permutation",
                "median_bias",
            )
        ),
        "H1",
    )
    h2 = data["general_recovery_extension"]
    require(
        h2["protocol"] == "H2"
        and h2["status"] == "local_pass"
        and h2["replicates"] == 1000
        and h2["shortages"] == 0
        and h2["first_block_shortages"] == 7
        and h2["maximum_blocks"] == 4
        and h2["block_limit"] == 16
        and h2["total_blocks"] == 1009
        and h2["block_size"] == 16384
        and h2["retained"] == 8192
        and h2["without_source_2"] == "nonidentifiable",
        "H2",
    )
    names = {
        "source_0_error",
        "source_1_error",
        "source_2_error",
        "latent_equality",
        "shared_error",
    }
    require(set(h2["parameters"]) == names, "H2 contrasts")
    biases = []
    for name, p in h2["parameters"].items():
        require(
            p["sd"] > 0 and 0.90 <= p["coverage"] <= 0.98 and 0 < p["width"] <= 1, name
        )
        bias = abs(p["truth"] - p["mean"]) / p["sd"]
        require(abs(p["standardized_bias"] - bias) < 1e-10, name)
        biases.append(bias)
    require(
        abs(h2["median_bias"] - sorted(biases)[2]) < 1e-10 and h2["median_bias"] < 0.15,
        "H2 bias",
    )


def orbits(data: dict) -> None:
    r = data["general_orbit"]
    require(r["protocol"] == "O1" and len(r["frames"]) == len(PANELS), "O1")
    require(
        {x["dataset"].replace("-", "_") for x in r["frames"]} == set(PANELS),
        "O1 frames",
    )
    for x in r["frames"]:
        name = x["dataset"]
        frozen = data["literal_" + name.replace("-", "_")]["scores"]["splink"]
        a, b = x["literal"], x["singletons"]
        require(
            x["queries"] == frozen["n"]
            and x["positive"] == frozen["positive"]
            and 1 <= b["cells"] <= a["cells"] <= x["queries"],
            name,
        )
        for t in (a, b):
            require(
                0 <= t["mixed"] <= t["cells"]
                and t["mixed"] <= t["mixed_positives"] <= x["positive"]
                and t["mixed_positives"] <= t["mixed_queries"] <= x["queries"],
                name,
            )
        for metric in ("brier", "log_loss"):
            require(
                x["splink"][metric] == frozen[metric] and 0 <= a[metric] <= b[metric],
                name,
            )
            for margin in (0.02, 0.05):
                delta = b[metric] - (1 + margin) * frozen[metric]
                expected = (
                    "boundary"
                    if abs(delta) <= 1e-10
                    else ("excluded" if delta > 0 else "not_excluded")
                )
                require(x["point_criteria"][str(margin)][metric] == expected, name)


def tokens(data: dict) -> None:
    """Bind all six F2 reports to F1 and recompute each signed loss contrast."""
    oracle = data["general_token_oracle"]
    require(
        oracle["protocol"] == "F2"
        and oracle["support_checks"] == 24
        and oracle["problems"] == 42
        and oracle["forests"] == 832176
        and oracle["partitions"] == 95292
        and set(oracle["errors"])
        == {
            "normalization",
            "rare_relative",
            "density",
            "log_root",
            "order",
            "evidence",
            "tails",
            "partition",
        }
        and 0
        <= min(oracle["errors"].values())
        <= max(oracle["errors"].values())
        == oracle["max_error"]
        < 1e-10
        and oracle["min_control"] > 1e-5,
        "F2 oracle",
    )
    arms = {"equality", "overlap", "joint"}
    controls = {"prevalence", "splink"}
    comparisons = {
        "overlap_minus_equality": ("overlap", "equality", 1),
        "joint_minus_overlap": ("joint", "overlap", 1),
    }
    for arm in arms:
        for margin in (0, 2, 5):
            suffix = f"_{margin}pct" if margin else ""
            comparisons[arm + "_minus_splink" + suffix] = (
                arm,
                "splink",
                1 + margin / 100,
            )
    ranges = dict.fromkeys(arms, 0)
    pairs = positive = 0
    for name in PANELS:
        r = data["token_" + name]
        f = data["forest_" + name]
        p = r["per_arm"]
        t, n = r["training"], r["roster"]
        s = t + n
        require(
            r["protocol"] == "F2"
            and all(
                r[k] == f[k]
                for k in (
                    "dataset",
                    "training",
                    "roster",
                    "units",
                    "universe",
                    "stream",
                    "seed",
                    "resamples",
                    "selection",
                )
            )
            and p["linked"] == f["complete_training_links"]
            and 0 < p["unlinked"] <= math.comb(t, 2) - p["linked"]
            and p["work"] == 16384 * s * s + 65536 * s + 65536 <= 17247043584
            and p["bytes"] == 16384 * s + 16 * n * (n - 1) + 1048576 <= 22011904
            and r["recurrence_terms"]
            == 600 * sum(i * i for i in range(n))
            <= 26764953600
            and set(r["scores"]) == set(r["intervals"]) == arms | controls
            and set(r["diagnostics"]) == arms
            and set(r["points"]) == set(r["differences"]) == set(comparisons),
            name,
        )
        for key, size in (("training", t), ("test", n)):
            projection = r["projection"][key]
            require(
                len(projection) == 2
                and all(
                    0 <= x["absent"] <= size
                    and 0 <= x["long_sequences"] <= size - x["absent"]
                    and 0 <= x["long_tokens"] <= 5 * (size - x["absent"])
                    for x in projection
                ),
                name,
            )
        frozen = f["scores"]["splink"]
        pairs += frozen["n"]
        positive += frozen["positive"]
        scores = r["scores"]
        for key, v in scores.items():
            require(
                v["n"] == frozen["n"] == sum(b[2] for b in v["bins"])
                and v["positive"] == frozen["positive"]
                and 0 <= v["brier"] <= 1
                and 0 <= v["ece"] <= 1
                and 0 <= v["average_precision"] <= 1
                and math.isfinite(v["log_loss"])
                and v["log_loss"] >= 0
                and len(v["risk_coverage"]) == 7,
                name,
            )
            if key in controls:
                require(
                    all(
                        abs(v[k] - f["scores"][key][k]) < 1e-10
                        for k in ("log_loss", "brier", "average_precision", "ece")
                    ),
                    name,
                )
            else:
                d = r["diagnostics"][key]
                require(
                    d["orders"] == 100
                    and math.isfinite(d["log_evidence"])
                    and d["log_evidence"] <= 0
                    and 0 <= d["over_tenth"] <= v["n"]
                    and 0 <= d["mean_range"] <= d["max_range"] <= 1
                    and 0.01 - 1e-10 <= d["max_weight"] <= 1 + 1e-10
                    and 1 - 1e-10 <= d["effective_orders"] <= 100 + 1e-10
                    and 1 - 1e-10 <= d["max_weight"] * d["effective_orders"],
                    name,
                )
                ranges[key] += d["over_tenth"]
        for key, interval in (r["differences"] | r["intervals"]).items():
            for metric in ("brier", "log_loss"):
                q = interval[metric]
                lo, hi = q["interval"]
                require(
                    q["valid"] == 2000
                    and math.isfinite(lo)
                    and math.isfinite(hi)
                    and lo <= hi,
                    name,
                )
                if key in controls:
                    ref = f["intervals"][key][metric]
                    require(
                        ref["valid"] == q["valid"]
                        and all(
                            abs(x - y) < 1e-10
                            for x, y in zip(q["interval"], ref["interval"], strict=True)
                        ),
                        name,
                    )
                if key in comparisons:
                    a, b, scale = comparisons[key]
                    require(
                        abs(
                            r["points"][key][metric]
                            - (scores[a][metric] - scale * scores[b][metric])
                        )
                        < 1e-10,
                        name,
                    )
        joint = scores["joint"]
        require(joint["slope"] > 1.10 and joint["ece"] <= 0.03, name)
        for m in ("log_loss", "brier"):
            require(
                (r["differences"]["joint_minus_splink"][m]["interval"][1] < 0)
                == (name in {"abt_buy", "amazon_google"})
                and (joint[m] > 1.05 * frozen[m]) == (name in {"cora", "restaurant"}),
                name,
            )
    require(
        (pairs, positive) == (451717, 923)
        and ranges == {"equality": 157, "overlap": 4704, "joint": 2448},
        "F2 totals",
    )


def forests(data: dict) -> None:
    for stream, name in enumerate(PANELS, 100):
        r = data["forest_" + name]
        earlier = data["literal_" + name]
        n = r["roster"]
        require(
            r["protocol"] == "F1"
            and r["seed"] == 20261230
            and r["resamples"] == 2000
            and r["stream"] == stream
            and all(
                r[k] == earlier[k]
                for k in (
                    "dataset",
                    "selection",
                    "training",
                    "roster",
                    "units",
                    "universe",
                )
            )
            and 2 <= n <= 512
            and 2 <= r["training"] <= 512
            and 0 < r["complete_training_links"] <= math.comb(r["training"], 2)
            and r["recurrence_terms"]
            == 400 * sum(i * i for i in range(n))
            <= 17843302400,
            name,
        )
        channels = {"joint", "independent"}
        controls = {"prevalence", "splink"}
        universe = earlier["scores"]["splink"]
        require(
            set(r["scores"]) == set(r["intervals"]) == channels | controls
            and set(r["diagnostics"]) == channels
            and set(r["differences"])
            == {"joint_minus_" + k for k in controls | {"independent"}},
            name,
        )
        for predictions in (r["intervals"], r["differences"]):
            for interval in predictions.values():
                require(set(interval) == {"brier", "log_loss"}, name)
                for bounds in interval.values():
                    lower, upper = bounds["interval"]
                    require(
                        bounds["valid"] == 2000
                        and math.isfinite(lower)
                        and math.isfinite(upper)
                        and lower <= upper,
                        name,
                    )
        for key, score in r["scores"].items():
            require(
                score["n"] == universe["n"]
                and score["positive"] == universe["positive"]
                and sum(b[2] for b in score["bins"]) == score["n"]
                and 0 <= score["brier"] <= 1
                and 0 <= score["ece"] <= 1
                and 0 <= score["average_precision"] <= 1
                and math.isfinite(score["log_loss"])
                and score["log_loss"] >= 0,
                name,
            )
            if key in controls:
                require(
                    all(
                        abs(score[k] - earlier["scores"][key][k]) < 1e-10
                        for k in ("brier", "log_loss")
                    ),
                    name,
                )
        for diag in r["diagnostics"].values():
            require(
                diag["orders"] == 100
                and 0 <= diag["reference_spread"] < 1e-10
                and math.isfinite(diag["log_evidence"])
                and diag["log_evidence"] <= 0
                and 0 <= diag["mean_range"] <= diag["max_range"] <= 1
                and 0 <= diag["over_tenth"] <= universe["n"]
                and 0.01 - 1e-10 <= diag["max_weight"] <= 1 + 1e-10
                and 1 - 1e-10 <= diag["effective_orders"] <= 100 + 1e-10
                and 1 - 1e-10 <= diag["max_weight"] * diag["effective_orders"]
                and diag["max_weight"] ** 2 * diag["effective_orders"] <= 1 + 1e-10,
                name,
            )


def learning(data: dict) -> None:
    oracle = data["general_learning_oracle"]
    require(
        oracle["protocol"] == "U1"
        and oracle["cases"] == 35
        and 0 <= oracle["max_error"] < 1e-10,
        "U1 oracle",
    )
    r = data["general_learning"]
    arms = {"prior", "unlabelled", "noisy", "verified", "complete", "oracle"}
    require(
        r["protocol"] == "U1"
        and r["seed"] == 20261231
        and r["replicates"] == 1000
        and r["grid_counts"] == [142, 263, 264, 331]
        and r["training_rosters"] == 12
        and r["training_rows"] == 48
        and r["forecast_rows"] == 6
        and r["resamples"] == 2000
        and set(r["scores"]) == arms
        and set(r["minus_unlabelled"]) == arms - {"unlabelled"},
        "U1 design",
    )
    losses = {}
    for arm, result in r["scores"].items():
        p, q = result["parameter"], result["pairs"]
        require(
            0 < p["true_mass"] <= 1
            and 0 <= p["brier"] <= 2
            and 0.95 <= p["set_mass"] <= 1
            and 1 <= p["set_size"] <= 4
            and 0 <= p["included"] <= 1
            and q["n"] == r["replicates"] * math.comb(r["forecast_rows"], 2)
            and q["positive"] == 2103
            and 0 <= q["brier"] <= 1
            and 0 <= q["average_precision"] <= 1
            and math.isfinite(q["slope"])
            and math.isfinite(q["intercept"])
            and all(0 <= score["log_loss"] < math.inf for score in (p, q)),
            arm,
        )
        bins = q["bins"]
        error = math.fsum(b[2] * abs(b[3] - b[4]) for b in bins)
        require(
            sum(b[2] for b in bins) == q["n"]
            and abs(math.fsum(b[2] * b[4] for b in bins) - q["positive"]) < 1e-10
            and abs(error / q["n"] - q["ece"]) < 1e-10
            and all(
                0 <= b[0] <= b[3] <= b[1] <= 1 and b[2] > 0 and 0 <= b[4] <= 1
                for b in bins
            ),
            arm,
        )
        curve = q["risk_coverage"]
        require(
            [x[0] for x in curve] == [0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 1.0]
            and curve[0][1] == 1
            and curve[-1] == [1, 0, None, None]
            and all(a[1] >= b[1] for a, b in pairwise(curve)),
            arm,
        )
        if arm == "oracle":
            require(
                p["true_mass"] == p["set_mass"] == p["set_size"] == p["included"] == 1
                and p["brier"] == p["log_loss"] == 0,
                arm,
            )
        losses[arm] = {
            f"{kind}_{metric}": score[metric]
            for kind, score in (("parameter", p), ("pair", q))
            for metric in ("brier", "log_loss")
        }
    base = losses["unlabelled"]
    for arm, contrasts in r["minus_unlabelled"].items():
        require(set(contrasts) == set(base), arm)
        for key, delta in contrasts.items():
            low, high = delta["interval"]
            require(
                abs(losses[arm][key] - base[key] - delta["difference"]) < 1e-10
                and -math.inf < low <= high < math.inf,
                key,
            )
            if arm in {"noisy", "verified", "complete"}:
                require(
                    high < 0 if key.startswith("parameter_") else low < 0 < high, key
                )


SAMPLERS = {"auxiliary", "partial", "collapsed", "uniform_split", "guided_split"}
LOSSES = {"Binder", "asymmetric", "VI"}


def population_design(r: dict, protocol: str, seed: int) -> None:
    require(
        r["protocol"] == protocol
        and r["seed"] == seed
        and r["replicates"] == sum(r["scenarios"]) == 100
        and r["resamples"] == 2000
        and r["roster"] == 12
        and r["queries"] == 66
        and r["critical"] == 8
        and r["status"] == "indeterminate"
        and r["budget"]
        == {"work": 10**12, "bytes": 2**29, "chains": 4, "draws": 1024, "burn": 512}
        and r["selection"]
        == {
            "profile": "standard_entity_resolution",
            "prior": {"family": "mep-v1", "lambda_ppm": 250000, "discount_ppm": 0},
        }
        and set(r["methods"]) == SAMPLERS,
        protocol,
    )


def population_study(r: dict, protocol: str, seed: int) -> None:
    population_design(r, protocol, seed)
    for result in r["methods"].values():
        counts = result["diagnostics"]
        require(
            sum(counts.values()) == 7300
            and counts["constant"] >= 100
            and set(result["risk"]) == LOSSES,
            protocol,
        )


def subset(data: dict) -> None:
    a = data["general_subset_oracle"]
    b = data["general_subset_exhaustive"]
    require(
        a["protocol"] == b["protocol"] == "X1"
        and a["cases"] == 35
        and a["profiles"] == 5
        and 0 <= a["max_error"] < 1e-10
        and 0 <= a["profile_error"] < 1e-10
        and b["index"] == 0
        and b["roster"] == 12
        and b["worlds"] == 4213597
        and b["actions"] == 512
        and 0
        <= min(b["errors"].values())
        <= max(b["errors"].values())
        == b["max_error"]
        < 1e-10,
        "X1 oracles",
    )
    r = data["general_subset_study"]
    population_study(r, "X1", 20270101)
    require(
        r["scenarios"] == [16, 39, 22, 23] and set(r["reference"]["risks"]) == LOSSES,
        "X1",
    )
    totals = {loss: [0, 0] for loss in LOSSES}
    for result in r["methods"].values():
        for arm in ("empirical", "conditional"):
            scores = result[arm]["scores"]
            require(
                scores["n"] == 6600
                and scores["positive"] == 1537
                and result[arm]["zero_tails"] == 0
                and 0
                <= result[arm]["mean_absolute_error"]["mean"]
                <= result[arm]["max_absolute_error"]
                <= 1,
                arm,
            )
        for loss, cost in result["risk"].items():
            totals[loss][0] += cost["missed"]
            totals[loss][1] += cost["misordered"]
            parts = [
                cost[k] for k in ("search_unique", "selection_unique", "total_unique")
            ]
            search, selection, total = (p["mean"] for p in parts)
            require(
                all(p["n"] == 100 and p["valid"] == 2000 for p in parts)
                and cost["search"] == parts[0]
                and 0 <= selection < search
                and abs(total - search - selection) < 1e-10,
                loss,
            )
    require(
        totals == {"Binder": [350, 20], "asymmetric": [101, 8], "VI": [287, 22]},
        "X1 decomposition",
    )


def sample_risk(data: dict) -> None:
    a = data["general_sample_risk_oracle"]
    require(
        a["protocol"] == "X2"
        and a["cases"] == 7
        and a["draws"] == 119
        and a["replicated"] == 357
        and 0 <= a["max_error"] < 1e-10,
        "X2 oracle",
    )
    r = data["general_sample_risk_study"]
    population_study(r, "X2", 20270102)
    require(r["scenarios"] == [16, 25, 26, 33], "X2 scenarios")
    totals = {loss: [0] * 6 for loss in LOSSES}
    for method, result in r["methods"].items():
        require(
            result["status"] == "indeterminate"
            and result["runs"] == 100
            and 0 <= result["max_rescore_error"] < 1e-10,
            method,
        )
        for loss, item in result["risk"].items():
            restricted_tie = int(method == "uniform_split" and loss == "Binder")
            n = 100 - restricted_tie
            require(
                item["strata"]
                == {
                    "both_tied": 0,
                    "restricted_tied": restricted_tie,
                    "global_tied": 0,
                    "unique": n,
                },
                loss,
            )
            outcomes = item["outcomes"]
            values = [outcomes[k] for k in ("better", "worse", "equal")]
            require(sum(values) == n and sum(values[:2]) <= item["outside"] <= n, loss)
            values.extend(item[k] for k in ("outside", "missed", "misordered"))
            totals[loss] = [x + y for x, y in zip(totals[loss], values, strict=True)]
            for key in (
                "search",
                "ranking",
                "restricted_unique",
                "global_unique",
                "restricted",
                "global",
                "paired_search",
                "paired_ranking",
                "empirical_difference",
                "exact_difference",
            ):
                point = item[key]
                lo, hi = point["interval"]
                require(
                    point["n"] == (100 if key in ("search", "global_unique") else n)
                    and point["valid"] == 2000
                    and -math.inf < lo <= hi < math.inf
                    and math.isfinite(point["mean"]),
                    key,
                )
                if key.endswith("difference"):
                    require(hi < 0 and point["mean"] < 0, key)
                else:
                    require(point["mean"] >= 0, key)
            local = item["restricted"]["mean"]
            full = item["global"]["mean"]
            require(
                abs(
                    local
                    - item["paired_search"]["mean"]
                    - item["paired_ranking"]["mean"]
                )
                < 1e-10
                and abs(full - local - item["exact_difference"]["mean"]) < 1e-10,
                loss,
            )
    require(
        totals
        == {
            "Binder": [338, 3, 158, 341, 339, 11],
            "asymmetric": [90, 1, 409, 91, 91, 6],
            "VI": [245, 9, 246, 254, 250, 7],
        },
        "X2 comparisons",
    )


def pair_precision(d: dict, n: int, known: bool) -> None:
    require(
        d["pairs"] == n
        and 0
        <= d["critical_passed"]
        <= min(d["passed"], 8 * n // (66 if known else 32))
        and d["passed"] <= n,
        "X3 coverage",
    )
    for key in ("link", "separate"):
        side = d[key]
        require(
            d["passed"] <= side["passed"] <= side["defined"] <= n
            and side["passed"]
            + max(
                side["gap_failures"],
                side["unresolved"],
                sum(side[k] for k in ("constant", "threshold", "undefined")),
            )
            <= n
            and 0 <= side["gap"] <= 1,
            key,
        )
        if known:
            require(
                0 <= side["passed_over_twice"] <= min(d["passed"], side["over_twice"])
                and side["over_twice"] <= side["defined"],
                key,
            )
        else:
            require(
                side["passed_over_twice"] is None and side["over_twice"] is None, key
            )


def pair_condition(data: dict) -> None:
    a = data["general_pair_oracle"]
    require(
        a["protocol"] == "X3"
        and a["cases"] == 35
        and a["controls"] == 20
        and a["groups"] == 35335
        and a["world_queries"] == 690045
        and a["placements"] == 10690
        and a["lost_tail_refused"] is True
        and 0 <= a["max_error"] < 1e-10
        and 0 <= a["rare_relative"] < 1e-10,
        "X3 oracle",
    )
    r = data["general_pair_study"]
    population_design(r, "X3", 20270103)
    require(r["reference"]["n"] == 6600, "X3 reference")
    for name, item in r["methods"].items():
        old = item["original"]
        require(
            item["indeterminate"] == item["runs"] == 100
            and old["constant"] >= 100
            and sum(old[k] for k in ("passed", "constant", "undefined", "threshold"))
            == 7300,
            name,
        )
        pair_precision(item["diagnostics"], 6600, True)
        values = item["estimators"]
        require(
            set(values) == {"empirical", "within", "joint"}
            and all(
                v["scores"]["n"] == 6600
                and v["scores"]["positive"] == r["reference"]["positive"]
                for v in values.values()
            )
            and values["within"]["zero_tails"] == values["joint"]["zero_tails"] == 0,
            name,
        )
        for v in values.values():
            require(0 <= v["mse"]["mean"] <= v["mae"]["mean"] <= v["worst"] <= 1, name)
            for k in ("mae", "mse"):
                require(v[k]["n"] == 100 and v[k]["valid"] == 2000, name)
        for key in ("empirical", "within"):
            c = item["joint_minus"][key]
            lo, hi = c["interval"]
            delta = values["joint"]["mse"]["mean"] - values[key]["mse"]["mean"]
            require(
                abs(c["mean"] - delta) < 1e-14
                and -1 <= lo <= hi <= 1
                and c["n"] == c["better"] + c["worse"] + c["tie"] == 100
                and c["valid"] == 2000,
                name,
            )
    for dataset in PANELS:
        x = data["pair_" + dataset]
        frame = data["literal_" + dataset]
        require(
            x["protocol"] == "X3"
            and x["status"] == "indeterminate"
            and x["controls_reproduced"] is True
            and x["monitor_count"] == 32
            and x["critical"] == 8
            and x["queries"] == frame["scores"]["v2_empirical"]["n"]
            and all(
                x[k] == frame[k] for k in ("dataset", "roster", "budget", "selection")
            )
            and x["original"] == frame["diagnostics"]["v2"]["binary_and_structure"]
            and x["within"] == frame["diagnostics"]["v2"]["conditional_sides"],
            dataset,
        )
        require(x["refused"] is False and x["zero_tails"]["joint"] == 0, dataset)
        pair_precision(x["diagnostics"], 32, False)
        require(
            len(x["differences"]) == 3
            and all(0 <= d["mean"] <= d["max"] <= 1 for d in x["differences"].values()),
            dataset,
        )
    require(
        sum(data["pair_" + name]["queries"] for name in PANELS) == 451717, "X3 panels"
    )
    require(
        sum(data["pair_" + name]["zero_tails"]["empirical"] for name in PANELS) == 32,
        "X3 zeros",
    )
    require(
        sum(data["pair_" + name]["within"]["passed"] for name in PANELS) == 250,
        "X3 baseline",
    )
    require(
        sum(data["pair_" + name]["diagnostics"]["passed"] for name in PANELS) == 192,
        "X3 monitors",
    )

    require(
        r["scenarios"] == [11, 26, 37, 26] and r["reference"]["positive"] == 1621,
        "X3 truth",
    )
    for name, pairs, critical, exceed, joint_exceed, all_pass in (
        ("auxiliary", 6563, 799, 367, 366, 96),
        ("partial", 6549, 795, 333, 332, 93),
        ("collapsed", 6543, 797, 391, 391, 95),
        ("uniform_split", 6533, 794, 295, 295, 94),
        ("guided_split", 6572, 800, 264, 264, 95),
    ):
        result = r["methods"][name]
        diag = result["diagnostics"]
        require(
            diag["passed"] == pairs
            and diag["critical_passed"] == critical
            and result["all_pairs_passed"] == all_pass
            and result["estimators"]["empirical"]["zero_tails"] == 0,
            name,
        )
        for side in ("link", "separate"):
            values = diag[side]
            require(
                values["defined"] == 6600
                and values["over_twice"] == exceed
                and values["passed_over_twice"] == joint_exceed
                and values["passed"] + values["constant"] == 6600
                and values["gap_failures"] == values["unresolved"] == 0,
                name,
            )
        for k, delta in result["joint_minus"].items():
            worse = int(k == "within" and name == "guided_split") * 2
            require(
                delta["worse"] == worse
                and delta["better"] == 100 - worse
                and delta["interval"][1] < 0
                and delta["mean"] < 0,
                name,
            )


def fitted_copy(data: dict) -> None:
    """Preserve the support, independent controls and negative F3 results."""
    oracle = data["general_fitted_oracle"]
    require(
        oracle["protocol"] == "F3"
        and oracle["mask_checks"] == 32
        and oracle["cells"] == 224
        and oracle["mixtures"] == 56
        and oracle["forests"] == 4452672
        and oracle["partitions"] == 517344
        and oracle["mixed_partitions"] == 42352
        and oracle["min_control"] > 1e-5
        and 0 <= oracle["max_error"] == max(oracle["errors"].values()) < 1e-10,
        "F3 oracle",
    )
    total = positives = 0
    arms = {"fixed", "distortion", "cardinality", "joint"}
    for name, n, k, q, hits, a, ak, t, tk in (
        ("sn", 504, 449, 126756, 88, 127, 118, 140, 118),
        ("cora", 165, 89, 13530, 169, 184, 46, 166, 47),
        ("restaurant", 504, 461, 126756, 43, 157, 145, 153, 146),
        ("abt_buy", 511, 254, 65280, 257, 254, 126, 258, 127),
        ("amazon_google", 512, 374, 54300, 138, 260, 188, 252, 188),
        ("dblp_acm", 512, 284, 65095, 228, 252, 139, 259, 139),
        ("new_abt_buy", 512, 252, 65520, 260, 254, 126, 258, 127),
        ("new_amazon_google", 512, 366, 55132, 146, 260, 188, 252, 188),
        ("new_dblp_acm", 511, 281, 64900, 230, 252, 139, 259, 139),
    ):
        r = data["fitted_" + name]
        fresh = name.startswith("new_")
        key = name.removeprefix("new_")
        old = data["token_" + key]
        audit = r["audit"]
        require(
            r["protocol"] == "F3"
            and r["refusal"] is None
            and r["dataset"] == old["dataset"]
            and r["fresh"] is fresh
            and r["roster"] == n
            and r["units"] == k
            and r["training"] == a + t == old["training"]
            and r["cells"] == 16
            and r["orders"] == 100
            and r["resamples"] == 2000
            and r["stream"] == old["stream"] + 100 * int(fresh)
            and r["recurrence_terms"] == 3400 * sum(i * i for i in range(n))
            and set(r["diagnostics"]) == arms
            and set(r["scores"]) == arms | {"prevalence", "splink", "f2"}
            and len(r["points"]) == 15
            and r["points"].keys() == r["differences"].keys()
            and 0 <= audit["separation_error"] < 1e-10
            and 0 <= audit["omitted_mass_bound"] < 3e-303,
            name,
        )
        for label, rows, count in (
            ("dictionary", a, ak),
            ("labelled", t, tk),
            ("test", n, k),
        ):
            f = r["folds"][label]
            require(
                f["rows"] == rows and f["units"] == count and sum(f["sources"]) == rows,
                name,
            )
        for charge in ("training_charge", "prediction_charge"):
            x = audit[charge]
            require(
                x["linked"] > 0
                and x["unlinked"] > 0
                and x["bytes"] <= 536870912
                and x["work"] <= 10**12,
                name,
            )
        scores = r["scores"]
        for values in scores.values():
            require(
                values["n"] == q
                and values["positive"] == hits
                and sum(b[2] for b in values["bins"]) == q
                and len(values["risk_coverage"]) == 7,
                name,
            )
        if fresh:
            matched = data["fitted_" + key]
            for label in ("dictionary", "labelled"):
                require(r["folds"][label] == matched["folds"][label], name)
            for arm in arms:
                require(
                    r["diagnostics"][arm]["training"]
                    == matched["diagnostics"][arm]["training"],
                    name,
                )
        else:
            for current, previous in (
                ("f2", "joint"),
                ("splink", "splink"),
                ("prevalence", "prevalence"),
            ):
                for metric in ("brier", "log_loss", "average_precision", "ece"):
                    require(
                        abs(scores[current][metric] - old["scores"][previous][metric])
                        < 1e-10,
                        name,
                    )
        joint = r["diagnostics"]["joint"]
        require(
            joint["training"]["gamma"] > 1.99999
            and joint["prediction"]["gamma"] > 1.99999
            and joint["prediction"]["effective_cells"] < 1.00001
            and joint["variance_over_cent"] == 0
            and joint["max_variance"] < 3e-7
            and scores["joint"]["ece"] <= 0.03
            and scores["joint"]["slope"] < 0.90
            and scores["f2"]["slope"] > 1.10,
            name,
        )
        for method in ("fixed", "f2", "splink"):
            contrast = "joint_minus_" + method
            for metric in ("brier", "log_loss"):
                delta = scores["joint"][metric] - scores[method][metric]
                require(abs(delta - r["points"][contrast][metric]) < 1e-10, name)
                if metric == "brier":
                    require(
                        delta > 0
                        and (r["differences"][contrast][metric]["interval"][0] > 0)
                        == (name != "cora"),
                        name,
                    )
        for intervals in (r["intervals"], r["differences"]):
            require(
                all(
                    v["valid"] == 2000 and len(v["interval"]) == 2
                    for d in intervals.values()
                    for v in d.values()
                ),
                name,
            )
        total += q
        positives += hits
    require((total, positives) == (637269, 1559), "F3 population")


def conditional_contrasts(report: dict, name: str) -> None:
    """Check all paired estimates and the direction of the interaction."""
    scores = report["scores"]
    points = report["points"]
    require(len(points) == 18 and points.keys() == report["differences"].keys(), name)
    for metric in ("brier", "log_loss"):
        loss = {k: v[metric] for k, v in scores.items()}
        expected = {
            k: loss[k[:2]] - loss[k[-2:]]
            for k in (
                "CC_minus_JJ",
                "JC_minus_JJ",
                "CC_minus_CJ",
                "CC_minus_JC",
                "CJ_minus_JJ",
            )
        }
        expected["interaction"] = expected["CC_minus_JC"] - expected["CJ_minus_JJ"]
        for key in ("fixed", "f2", "splink", "prevalence"):
            for extra, suffix in ((1.0, ""), (1.02, "_2pct"), (1.05, "_5pct")):
                expected["CC_minus_" + key + suffix] = loss["CC"] - extra * loss[key]
        for key, value in expected.items():
            require(abs(points[key][metric] - value) < 1e-10, name)
    for label in ("intervals", "differences"):
        for values in report[label].values():
            require(set(values) == {"brier", "log_loss"}, name)
            for estimate in values.values():
                lo, hi = estimate["interval"]
                require(
                    estimate["valid"] == 2000
                    and math.isfinite(lo)
                    and math.isfinite(hi)
                    and lo <= hi,
                    name,
                )


def conditional(data: dict) -> None:
    """Preserve the prospective F4 experiment and its complete evaluation frame."""
    oracle = data["general_conditional_oracle"]
    require(
        oracle["protocol"] == "F4"
        and oracle["native_events"] == 896
        and oracle["forecast_scores"] == 168
        and oracle["forests"] == 4452672
        and oracle["partitions"] == 517344
        and oracle["mixtures"] == 56
        and oracle["partition_masses"] == 42352
        and oracle["wrong_order_gap"] > 0.04
        and 0 <= oracle["max_error"] == max(oracle["errors"].values()) < 1e-10,
        "F4 oracle",
    )
    arms = {"CC", "JC", "CJ", "JJ"}
    controls = {"fixed", "f2", "splink", "prevalence"}
    totals = [0, 0]
    for index, frame in enumerate(("original", "additional", "third")):
        for dataset in PANELS[3:] if index else PANELS:
            name = "conditional_" + frame + "_" + dataset
            r = data[name]
            old = data[("fitted_new_" if index == 1 else "fitted_") + dataset]
            scores = r["scores"]
            n = r["roster"]
            audit = r["audit"]
            require(
                r["protocol"] == "F4"
                and r["frame"] == frame
                and r["refusal"] is None
                and r["dataset"] == old["dataset"]
                and r["training"] == old["training"]
                and r["selection"] == old["selection"]
                and r["universe"] == old["universe"]
                and r["seed"] == old["seed"]
                and r["stream"] == data["fitted_" + dataset]["stream"] + index * 100
                and r["resamples"] == 2000
                and r["orders"] == 100
                and r["cells"] == 16
                and r["recurrence_terms"] == 3400 * sum(i * i for i in range(n))
                and set(scores) == arms | controls
                and scores.keys() == r["intervals"].keys()
                and set(r["partition"]) == set(r["diagnostics"]) == arms
                and set(audit["tv"])
                == {"CC_JC", "CC_CJ", "CC_JJ", "JC_CJ", "JC_JJ", "CJ_JJ"}
                and all(0 <= v <= 1 + 1e-10 for v in audit["tv"].values())
                and all(
                    0 <= audit[k] < 1e-10
                    for k in ("training_error", "prediction_error", "jj_error")
                )
                and 0 <= audit["omitted_mass_bound"] < 1e-299,
                name,
            )
            for fold in ("dictionary", "labelled"):
                require(r["folds"][fold] == old["folds"][fold], name)
            for charge in ("training_charge", "scoring_charge"):
                x = audit[charge]
                require(
                    0 < x["work"] <= 23957995520
                    and 0 < x["bytes"] <= 25354240
                    and x["linked"] > 0
                    and x["unlinked"] > 0,
                    name,
                )
            if index < 2:
                require(r["folds"] == old["folds"], name)
                for k in ("omitted_mass_bound", "omitted_products", "omitted_weights"):
                    require(audit["control"][k] == old["audit"][k], name)
                for k in controls | {"JJ"}:
                    was = old["scores"]["joint" if k == "JJ" else k]
                    for metric in ("brier", "log_loss"):
                        require(abs(scores[k][metric] - was[metric]) < 1e-10, name)
            test = r["folds"]["test"]
            q, links = test["pairs"], test["positive"]
            require(
                2 <= n == test["rows"] <= 512
                and test["units"] == r["units"]
                and 0 < links < q <= 130816,
                name,
            )
            for v in scores.values():
                require(
                    v["n"] == q
                    and v["positive"] == links
                    and sum(b[2] for b in v["bins"]) == q
                    and len(v["risk_coverage"]) == 7,
                    name,
                )
            for k in arms:
                d = r["diagnostics"][k]
                p = r["partition"][k]
                require(
                    p["log_only"] is False
                    and p["per_row"] > 0
                    and abs(math.log(p["per_row"]) - p["log_per_row"]) < 1e-10
                    and 0 <= d["max_unit_error"] < 1e-10
                    and abs(sum(d["tail_means"]) - 1) < 1e-10
                    and 0 <= d["mean_variance"] <= d["max_variance"] <= 0.25 + 1e-10
                    and 0 <= d["variance_over_cent"] <= q
                    and 0 <= d["upper_gamma"] <= 1 + 1e-10
                    and 1 - 1e-10 <= d["effective_cells"] <= 16 + 1e-10,
                    name,
                )
            conditional_contrasts(r, name)
            require(
                0 <= audit["control"]["omitted_mass_bound"] < 1e-299
                and all(
                    0 <= audit[k] <= 16
                    for k in ("training_omissions", "scoring_omissions")
                )
                and all(scores[k]["ece"] <= 0.03 for k in arms)
                and scores["CC"]["slope"] > 1.10
                and r["diagnostics"]["CC"]["upper_gamma"] < 0.052
                and audit["tv"]["CC_JC"] > 0.94
                and audit["tv"]["CC_CJ"] > 0.99,
                name,
            )
            for arm in ("JJ", "JC", "CJ"):
                require(
                    scores[arm]["slope"] < 0.90
                    and r["diagnostics"][arm]["upper_gamma"] > 0.99999
                    and r["partition"][arm]["per_row"]
                    > r["partition"]["CC"]["per_row"],
                    name,
                )
            for metric in ("brier", "log_loss"):
                require(
                    r["differences"]["CC_minus_JJ"][metric]["interval"][1] < 0
                    and (r["points"]["interaction"][metric] > 0)
                    == (dataset == "amazon_google"),
                    name,
                )
            require(
                (r["differences"]["CC_minus_f2_5pct"]["brier"]["interval"][0] > 0)
                == (dataset == "amazon_google" and index < 2),
                name,
            )
            if index:
                first = data["conditional_original_" + dataset]
                for arm in ("CC", "JC"):
                    for key in ("gamma", "lambda", "effective_cells", "upper_gamma"):
                        require(
                            r["diagnostics"][arm][key]
                            == first["diagnostics"][arm][key],
                            name,
                        )
            if index == 2:
                counts = {
                    "abt_buy": (511, 254, 65278, 257),
                    "amazon_google": (510, 356, 54824, 154),
                    "dblp_acm": (512, 276, 65311, 236),
                }
                require((n, r["units"], q, links) == counts[dataset], name)
            totals[0] += q
            totals[1] += links
    require(totals == [822682, 2206], "F4 population")


def independent(data: dict) -> None:
    name = "general_independent_oracle"
    exact = data[name]
    cases = exact["cases"]
    require(
        exact["protocol"] == "I1"
        and [(c["arm"], c["n"]) for c in cases]
        == [(arm, n) for arm in ("dp", "mep") for n in range(2, 9)]
        and sum(c["partitions"] for c in cases) == 10588
        and all(
            c["allocations"] == 2 * 4 ** c["n"] and 0 < c["acceptance"] <= 1
            for c in cases
        )
        and 0
        <= exact["maximum"]
        == max(max(c["errors"].values()) for c in cases)
        < 1e-10,
        name,
    )
    methods = {"auxiliary", "partial", "collapsed", "uniform_split", "guided_split"}
    sizes = {"empirical": 6600, "scenario": 200, "conditional": 6600, "stopping": 100}
    for arm, attempts, links in (("dp", 5003654, 2095), ("mep", 966034, 477)):
        name = "independent_" + arm
        r = data[name]
        a = r["verification"]
        require(
            r["protocol"] == "I1"
            and r["arm"] == arm
            and r["seed"] == 20270105
            and r["worker"]["verified"] is True
            and r["status"] == "indeterminate"
            and r["n"] == 12
            and r["queries"] == 66
            and r["critical"] == 4
            and r["replicates"] == sum(r["scenarios"]) == 100
            and r["resamples"] == 2000
            and r["reference"]["positive"] == links
            and r["reference"]["n"] == 6600
            and set(r["methods"]) == methods | {"direct"}
            and a["family"] == 27000
            and a["threshold"] == 0.05 / 27000
            and a["tested"] == sum(sizes.values())
            and a["missing"] == a["failed"] == 0
            and a["accepted"] == 100 * r["direct_draws"] == 409600
            and a["attempts"] == attempts <= a["generated"] <= attempts + 12700
            and 0 < a["theoretical_min"] <= a["theoretical_max"] < 1
            and 0 < a["conditional_se"] < a["empirical_se"] < 0.01
            and set(a["tests"]) == set(sizes),
            name,
        )
        for key, size in sizes.items():
            item = a["tests"][key]
            require(
                item["tested"] == size
                and item["failed"] == 0
                and a["threshold"] < item["minimum"] <= 1,
                name,
            )
        for key, m in r["methods"].items():
            d = m["diagnostics"]
            require(
                m["completed"] == m["attempted"] == d["indeterminate"] == 100
                and all(v == 0 for v in m["failures"].values())
                and sum(d[k] for k in ("constant", "passed", "threshold", "undefined"))
                == 7100
                and d["constant"] > 0,
                name,
            )
            for estimator in ("empirical", "conditional"):
                v = m[estimator]
                require(
                    v["scores"]["n"] == 6600
                    and v["scores"]["positive"] == links
                    and v["mse"]["valid"] == 2000
                    and v["mse"]["n"] == 100
                    and len(v["worst"]) == 2
                    and abs(v["worst"][0] - v["worst"][1]) < 1e-10,
                    name,
                )
                if key != "direct":
                    contrast = m["direct_minus_method_mse"][estimator]
                    delta = (
                        r["methods"]["direct"][estimator]["mse"]["mean"]
                        - v["mse"]["mean"]
                    )
                    lower, upper = contrast["interval"]
                    require(
                        contrast["n"] == 100
                        and contrast["valid"] == 2000
                        and abs(contrast["mean"] - delta) < 1e-10
                        and lower < 0
                        and (
                            upper < 0
                            if estimator == "conditional" or arm == "dp"
                            else upper > 0
                        ),
                        name,
                    )
    for n, attempts in ((504, 49849), (864, 49477), (4096, 50925)):
        name = f"independent_{n}"
        r = data[name]
        differences = r["absolute_difference"]
        require(
            r["protocol"] == "I1"
            and r["status"] == "indeterminate"
            and r["worker"]["verified"] is True
            and r["n"] == n
            and r["fields"] == r["sources"] == r["queries"] == 16
            and r["critical"] == 4
            and r["guides"] == (200000 if n == 4096 else 8000)
            and r["direct_draws"] == 4096
            and r["cap"] == 131072
            and r["budget"]
            == {
                "chains": 4,
                "burn": 512,
                "draws": 1024,
                "seed": 20261227,
                "bytes": 536870912,
                "work": 10**11,
            }
            and r["direct_budget"] == {"bytes": 536870912, "work": 10**12}
            and set(r["methods"]) == {"direct", "indexed_collapsed"}
            and r["methods"]["direct"]["attempts"] == attempts
            and set(differences) == {"conditional", "empirical"}
            and r["usage"]["max_rss_kib"] <= 16 << 20,
            name,
        )
        for v in differences.values():
            require(
                len(v["mean"]) == len(v["max"]) == 2
                and all(
                    0 <= x <= y <= 1 for x, y in zip(v["mean"], v["max"], strict=True)
                )
                and abs(v["max"][0] - v["max"][1]) < 1e-10,
                name,
            )
        for key, m in r["methods"].items():
            d = m["diagnostics"]
            b = r["direct_budget" if key == "direct" else "budget"]
            require(
                "failure" not in m
                and d["status"] == "indeterminate"
                and sum(d[k] for k in ("constant", "passed", "threshold", "undefined"))
                == 19
                and 0 < m["work"] <= b["work"]
                and 0 < m["bytes"] <= b["bytes"]
                and 0 < m["including_setup_seconds"] <= 1800,
                name,
            )


def collision(data: dict) -> None:
    name = "general_collision"
    r = data[name]
    require(
        r["protocol"] == "I2"
        and r["bootstrap"] == 2000
        and len(r["panels"]) == 6
        and sum(p["queries"] for p in r["panels"]) == 451717
        and sum(p["positive"] for p in r["panels"]) == 923,
        name,
    )
    for index, (dataset, p) in enumerate(zip(PANELS, r["panels"], strict=True)):
        base = data["literal_" + dataset]
        n, h = p["rows"], p["states"]
        a = n / (h * (1 + math.expm1(1) / 4))
        require(
            p["dataset"].replace("-", "_") == dataset
            and p["stream"] == index
            and n == base["roster"]
            and p["units"] == base["units"]
            and h == (4 if dataset == "cora" else 8)
            and abs(p["concentration"] - a) < 1e-10
            and abs(p["link_ceiling"] - 1 / (1 + a)) < 1e-10
            and abs(p["separation_floor"] - a / (1 + a)) < 1e-10
            and p["queries"] == base["scores"]["splink"]["n"]
            and p["positive"] == base["scores"]["splink"]["positive"],
            dataset,
        )
        f = p["positive"] / p["queries"]
        for k, bound in (
            ("brier", f * (a / (1 + a)) ** 2),
            ("log_loss", f * math.log1p(a)),
        ):
            control = base["scores"]["splink"][k]
            require(
                abs(p["floor"][k] - bound) < 1e-10
                and abs(p["splink"][k] - control) < 1e-10,
                dataset,
            )
            for margin in (0.02, 0.05):
                test = p["margins"][str(margin)][k]
                delta = bound - (1 + margin) * control
                lower, upper = test["interval"]
                excluded = dataset in ("restaurant", "cora", "dblp_acm") or (
                    dataset == "sn" and k == "brier"
                )
                require(
                    (delta > 0) == excluded
                    and (lower > 0) == excluded
                    and abs(delta - test["point"]) < 1e-10
                    and abs(delta) > 1e-10
                    and test["result"] == ("excluded" if delta > 0 else "not_excluded")
                    and test["valid"] == 2000
                    and math.isfinite(lower)
                    and math.isfinite(upper)
                    and lower <= upper,
                    dataset,
                )


def key_study(data: dict) -> None:
    """Verify every K1 paired contrast and preserve the original frame and vetoes."""
    oracle = data["general_key_oracle"]
    require(
        oracle["protocol"] == "K1"
        and oracle["cases"] == 16
        and oracle["partitions"] == 10592
        and set(oracle["errors"])
        == {"normalization", "evidence_moments", "pair", "log_tail"}
        and all(0 <= e < 1e-10 for e in oracle["errors"].values()),
        "key oracle",
    )
    depth = ("11", "30", "03", "33", "66")
    arms = {r + d for r in ("fixed", "integrated") for d in depth}
    totals = {d: [0, 0] for d in depth}
    rows = links = trials = slopes = margins = both = 0
    for name in sorted(KEY_PANELS):
        k = data[name]
        ref = data[name.replace("key_", "conditional_", 1)]
        require(
            k["protocol"] == "K1"
            and set(k["audit"]) == arms
            and set(k["scores"])
            == set(k["intervals"])
            == arms | {"prevalence", "splink"}
            and set(k["support"]) == set(depth)
            and all(
                k[x] == ref[x]
                for x in (
                    "dataset",
                    "frame",
                    "stream",
                    "resamples",
                    "selection",
                    "folds",
                    "training",
                    "roster",
                    "units",
                    "universe",
                )
            ),
            name,
        )
        for control in ("prevalence", "splink"):
            for metric in ("brier", "log_loss"):
                require(
                    abs(k["scores"][control][metric] - ref["scores"][control][metric])
                    < 1e-10
                    and all(
                        abs(a - b) < 1e-10
                        for a, b in zip(
                            k["intervals"][control][metric]["interval"],
                            ref["intervals"][control][metric]["interval"],
                            strict=True,
                        )
                    ),
                    name,
                )
        n, t = k["roster"], k["folds"]["labelled"]["rows"]
        p = k["folds"]["test"]["positive"]
        q = k["folds"]["test"]["pairs"]
        rows += q
        links += p
        for d in depth:
            key = k["support"][d]
            totals[d][0] += key["positive_equal"]
            totals[d][1] += key["negative_equal"]
            require(
                1 <= key["distinct"] <= n
                and 0 <= key["novel"] <= n
                and 0 <= key["positive_equal"] <= p
                and 0 <= key["negative_equal"] <= q - p,
                name,
            )
        for arm, audit in k["audit"].items():
            trials += 1
            require(
                audit["work"] == 64 * ((t + n + 1) ** 2 + (n + 1) ** 3)
                and audit["bytes"] == 1048576 + 512 * (n + 1) ** 2 + 128 * (t + n + 1)
                and len(audit["dropped"]) == 3
                and all(type(v) is int and v >= 0 for v in audit["dropped"])
                and 1 <= audit["group_count"] <= 256
                and 1 <= audit["group_pairs"] <= 32896,
                name,
            )
            for phase in ("training", "prediction"):
                log, mean, second = audit[phase]
                require(
                    math.isfinite(log)
                    and 0 < mean < 1
                    and mean * mean - 1e-12 <= second <= mean
                    and (not arm.startswith("fixed") or (mean, second) == (0.5, 0.25)),
                    name,
                )
            score = k["scores"][arm]
            require(
                score["n"] == q
                and score["positive"] == p
                and 0 <= score["ece"] <= 0.03
                and 0 <= score["average_precision"] <= 1,
                name,
            )
            calibrated = score["slope"] is not None and 0.9 <= score["slope"] <= 1.1
            within = all(
                score[m] <= 1.02 * k["scores"]["splink"][m]
                for m in ("brier", "log_loss")
            )
            slopes += calibrated
            margins += within
            both += calibrated and within
        contrasts = {}
        for rate in ("fixed", "integrated"):
            for a, b in (("33", "11"), ("33", "30"), ("33", "03"), ("66", "33")):
                contrasts[f"{rate}_{a}_minus_{b}"] = (rate + a, rate + b, 1.0)
        for d in depth:
            contrasts["integrated_minus_fixed_" + d] = (
                "integrated" + d,
                "fixed" + d,
                1.0,
            )
        for arm in arms:
            for label, factor in (("", 1.0), ("_2pct", 1.02), ("_5pct", 1.05)):
                contrasts[arm + "_minus_splink" + label] = (arm, "splink", factor)
        require(
            len(contrasts) == 43
            and contrasts.keys() == k["points"].keys() == k["differences"].keys(),
            name,
        )
        for tag, (a, b, factor) in contrasts.items():
            for metric in ("brier", "log_loss"):
                diff = k["scores"][a][metric] - factor * k["scores"][b][metric]
                require(abs(k["points"][tag][metric] - diff) < 1e-10, name)
        for interval in (*k["intervals"].values(), *k["differences"].values()):
            require(set(interval) == {"brier", "log_loss"}, name)
            for v in interval.values():
                lo, hi = v["interval"]
                require(
                    v["valid"] == 2000
                    and math.isfinite(lo)
                    and math.isfinite(hi)
                    and lo <= hi,
                    name,
                )
        require(
            all(
                k["points"][r + "_66_minus_33"]["log_loss"] > 0
                for r in ("fixed", "integrated")
            ),
            name,
        )
    require(
        (trials, rows, links, slopes, margins, both) == (120, 822682, 2206, 9, 3, 1),
        "K1 denominators",
    )
    require(
        totals
        == {
            "11": [739, 9245],
            "30": [1885, 15190],
            "03": [724, 6821],
            "33": [654, 1778],
            "66": [625, 1174],
        },
        "K1 observed agreements",
    )


def nested_floor(name: str, prior: dict, report: dict) -> None:
    """Compare partial preservation with the analytic K1 bound on each fixed frame."""
    n = report["roster"]
    d = prior["support"]["33"]["distinct"]
    g = prior["audit"]["fixed33"]["group_count"]
    b = n - d - g + 3
    frame = report["scores"]["fixed33"]
    p = frame["positive"] - prior["support"]["33"]["positive_equal"]
    expected = {
        "original": (7, 129, 65095),
        "additional": (6, 133, 64900),
        "third": (9, 124, 65311),
    }
    require(d > g and (b, p, frame["n"]) == expected[report["frame"]], name)
    share = p / frame["n"]
    limits = {"brier": share * (1 - b / n) ** 2, "log_loss": share * math.log(n / b)}
    for metric, limit in limits.items():
        below = metric == "brier" or report["frame"] != "additional"
        require(
            frame[metric] >= limit > 1.05 * report["scores"]["splink"][metric],
            name,
        )
        for tag in ("first_equal", "first_partial"):
            loss = report["scores"][tag][metric]
            require(loss < frame[metric] and (loss < limit) == below, name)


def nested_weights(name: str, cells: dict, kind: str) -> None:
    """Reconstruct discrete posterior weights from the cell log evidence ratios."""
    prior = (
        {"low_low": 0.5, "high_high": 0.5}
        if kind == "pooled"
        else {
            "low_low": 5 / 16,
            "low_high": 3 / 16,
            "high_low": 3 / 16,
            "high_high": 5 / 16,
        }
    )
    cell = cells[kind]
    previous = 0.0
    log_weights = [math.log(p) for p in prior.values()]
    for stage in ("training", "prediction"):
        log_weights = [
            w + cells[k][stage] for w, k in zip(log_weights, prior, strict=True)
        ]
        m = max(log_weights)
        total = m + math.log(math.fsum(math.exp(x - m) for x in log_weights))
        require(
            abs(cell[stage] - (total - previous)) < 1e-10
            and all(
                abs(x - total - y) < 1e-10
                for x, y in zip(log_weights, cell[stage + "_logs"], strict=True)
            ),
            name,
        )
        previous = total
        for key in (stage + "_dropped", stage + "_moment_dropped", "tail_dropped"):
            require(type(cell[key]) is int and cell[key] >= 0, name)


def nested_study(data: dict) -> None:
    """Check the K2 roster, all contrasts and coherent two-source updates."""
    oracle = data["general_nested_oracle"]
    require(
        oracle["protocol"] == "K2"
        and oracle["cases"] == 14
        and oracle["partitions"] == 11453
        and set(oracle["errors"])
        == {
            "normalization",
            "evidence",
            "tails",
            "log_tails",
            "moments",
            "control",
            "single_source",
            "permutation",
        }
        and all(0 <= x < 1e-10 for x in oracle["errors"].values()),
        "nested oracle",
    )
    axes = ("first", "second")
    arms = ("equal", "partial", "pooled", "hierarchical")
    parts = ("low_low", "low_high", "high_low", "high_high")
    refs = ("fixed33", "prevalence", "splink")
    totals = [0, 0, 0, 0, 0, 0]
    for name in sorted(NESTED_PANELS):
        r = data[name]
        prior = data[name.replace("nested_", "key_", 1)]
        require(
            r["protocol"] == "K2"
            and set(r["audit"]) == set(axes)
            and r["worker"]["verified"] is True
            and all(
                r[k] == prior[k]
                for k in (
                    "dataset",
                    "frame",
                    "selection",
                    "training",
                    "roster",
                    "units",
                    "universe",
                    "folds",
                    "stream",
                    "resamples",
                )
            ),
            name,
        )
        for ref in refs:
            for m in ("brier", "log_loss"):
                require(
                    abs(r["scores"][ref][m] - prior["scores"][ref][m]) < 1e-10
                    and all(
                        abs(x - y) < 1e-10
                        for x, y in zip(
                            r["intervals"][ref][m]["interval"],
                            prior["intervals"][ref][m]["interval"],
                            strict=True,
                        )
                    ),
                    name,
                )
        if name.endswith("_dblp_acm"):
            nested_floor(name, prior, r)
        count = r["scores"]["fixed33"]
        totals[0] += count["n"]
        totals[1] += count["positive"]
        comparisons = {}
        expected = set(refs)
        for a in axes:
            audit = r["audit"][a]
            cells = audit["cells"]
            for kind in ("pooled", "hierarchical"):
                nested_weights(name, cells, kind)
            require(
                set(cells) == set(parts) | set(arms) | {"joint"}
                and 0 <= audit["max_log_control_error"] < 1e-10
                and (
                    audit["single_source_gap"] is None
                    or 0 <= audit["single_source_gap"] < 1e-10
                ),
                name,
            )
            for k in (*parts, "joint", "partial", "equal"):
                cell = cells[k]
                require(
                    0 < cell["work"] <= 60_000_000_000
                    and 0 < cell["bytes"] <= 2**28
                    and 1 <= cell["group_pairs"] <= 130816
                    and 1 <= cell["group_count"] <= r["roster"]
                    and len(cell["dropped"]) == 3
                    and all(type(x) is int and x >= 0 for x in cell["dropped"])
                    and all(
                        cell[x] == cells["joint"][x]
                        for x in ("work", "bytes", "group_pairs", "group_count")
                    ),
                    name,
                )
            for stage in ("training", "prediction"):
                for cell in cells.values():
                    require(
                        math.isfinite(cell[stage])
                        and math.isfinite(cell["log_" + stage])
                        and abs(
                            cell["log_" + stage]
                            - cell[stage]
                            - cells["joint"]["log_" + stage]
                            + cells["joint"][stage]
                        )
                        < 1e-10,
                        name,
                    )
                for k in ("pooled", "hierarchical"):
                    logs = cells[k][stage + "_logs"]
                    mean, second = cells[k][stage + "_moments"]
                    w = [math.exp(x) for x in logs]
                    require(
                        len(w) == (2 if k == "pooled" else 4)
                        and abs(math.fsum(w) - 1) < 1e-10
                        and len(mean) == len(second) == 2,
                        name,
                    )
                    for s in (0, 1):
                        rate = (
                            (0.25, 0.75)
                            if k == "pooled"
                            else (
                                (0.25, 0.25, 0.75, 0.75)
                                if s == 0
                                else (0.25, 0.75, 0.25, 0.75)
                            )
                        )
                        for power, value in ((1, mean[s]), (2, second[s])):
                            require(
                                abs(
                                    value
                                    - math.fsum(
                                        x * y**power
                                        for x, y in zip(w, rate, strict=True)
                                    )
                                )
                                < 1e-10,
                                name,
                            )
            for arm in arms:
                tag = a + "_" + arm
                expected.add(tag)
                x = r["scores"][tag]
                require(
                    x["n"] == count["n"]
                    and x["positive"] == count["positive"]
                    and 0 <= x["ece"] <= 1
                    and 0 <= x["average_precision"] <= 1,
                    name,
                )
                totals[2] += 1
                totals[3] += x["slope"] is not None and 0.9 <= x["slope"] <= 1.1
                totals[4] += all(
                    x[m] <= 1.02 * r["scores"]["splink"][m]
                    for m in ("brier", "log_loss")
                )
                totals[5] += all(
                    r["differences"][tag + "_minus_splink_2pct"][m]["interval"][1] <= 0
                    for m in ("brier", "log_loss")
                )
                for ref in ("fixed33", "splink"):
                    for ending, q in (("", 1.0), ("_2pct", 1.02), ("_5pct", 1.05)):
                        comparisons[tag + "_minus_" + ref + ending] = (tag, ref, q)
            for x, y in (("hierarchical", "pooled"), ("pooled", "partial")):
                comparisons[a + "_" + x + "_minus_" + y] = (
                    a + "_" + x,
                    a + "_" + y,
                    1.0,
                )
        for arm in arms:
            comparisons["first_minus_second_" + arm] = (
                "first_" + arm,
                "second_" + arm,
                1.0,
            )
        require(
            expected == set(r["scores"]) == set(r["intervals"])
            and len(comparisons) == 56
            and comparisons.keys() == r["points"].keys() == r["differences"].keys(),
            name,
        )
        for tag, (x, y, mult) in comparisons.items():
            for m in ("brier", "log_loss"):
                require(
                    abs(
                        r["points"][tag][m]
                        - (r["scores"][x][m] - mult * r["scores"][y][m])
                    )
                    < 1e-10,
                    name,
                )
        for item in (*r["intervals"].values(), *r["differences"].values()):
            require(set(item) == {"brier", "log_loss"}, name)
            for values in item.values():
                lo, hi = values["interval"]
                require(
                    values["valid"] == 2000
                    and math.isfinite(lo)
                    and math.isfinite(hi)
                    and lo <= hi,
                    name,
                )
    require(totals == [822682, 2206, 96, 2, 4, 0], "K2 totals")


def source_controls(data: dict) -> None:
    """Keep all finite experiments, the rejected constant case and all simulation strata."""
    r = data["general_resolution_oracle"]
    require(
        r["protocol"] == "K3"
        and (r["comparisons"], r["saturated"], r["partitions"]) == (16, 1, 11416)
        and r["designs"]
        == {
            "none": 2352,
            "source_0": 3696,
            "source_1": 3696,
            "unordered": 6216,
            "ordered": 8232,
        }
        and set(r["errors"])
        == {
            "normalization",
            "emission",
            "equivalence",
            "log_tails",
            "weights",
            "odds",
            "means",
            "tails",
            "rate_bounds",
            "tail_bounds",
            "reversal",
            "relabelling",
        }
        and all(0 <= v < 1e-10 for v in r["errors"].values()),
        "resolution oracle",
    )
    s = data["general_resolution_recovery"]
    rows = s["rows"]
    require(
        s["protocol"] == "K3"
        and s["worker"]["verified"] is True
        and len(rows) == 40
        and 0 <= s["errors"]["training"] < 1e-10
        and {(row["truth"], row["design"], row["m"]) for row in rows}
        == {
            (k, d, m)
            for k in ("low_low", "low_high", "high_low", "high_high")
            for d in ("cross", "repeated")
            for m in (1, 4, 16, 64, 128)
        },
        "recovery denominator",
    )
    for x in rows:
        key = x["truth"]
        sides = key.split("_")
        require(
            x["draws"] == 1000
            and x["screen"] is False
            and all(rate > 0.98 for rate in x["coverage"])
            and 0 <= x["ties"] <= 1000
            and 0 <= x["mass"] <= 1
            and (
                x["correct"] is None
                if sides[0] == sides[1]
                else 0 <= x["correct"] <= 1000 - x["ties"]
            ),
            key,
        )
        if x["design"] == "cross":
            require(
                x["ties"] == 1000
                and (sides[0] == sides[1] or x["mass"] <= 0.5 + 1e-10),
                key,
            )
        for i, sense in enumerate(sides):
            bias = x["bias"][i]
            sd = x["empirical_sd"][i]
            rel = x["standardized"][i]
            require(
                0 <= x["coverage"][i] <= 1
                and 0 <= x["average_sd"][i] <= 0.25 + 1e-10
                and 0 <= x["rmse"][i] <= 0.5
                and 0 <= sd <= 0.26
                and (bias >= 0 if sense == "low" else bias <= 0)
                and (rel is None if sd == 0 else abs(abs(bias / sd) - rel) < 1e-10)
                and abs(x["rmse"][i] ** 2 - bias**2 - 0.999 * sd**2) < 1e-10,
                key,
            )
        mid = x["median"]
        require(
            (
                mid is None
                if None in x["standardized"]
                else abs(mid - sum(x["standardized"]) / 2) < 1e-10
            )
            and x["screen"]
            is (
                x["design"] == "repeated"
                and mid is not None
                and mid < 0.15
                and all(0.9 <= p <= 0.98 for p in x["coverage"])
            ),
            key,
        )


def source_update(name: str, audit: dict, cells: dict) -> None:
    """Rebuild the four-cell updates and check all sharp parameter bounds."""
    cells_order = ("low_low", "low_high", "high_low", "high_high")
    axes = ((0.25, 0.25, 0), (0.25, 0.75, -0.5), (0.75, 0.25, 0.5), (0.75, 0.75, 0))
    groups = {
        "none": ((0, 1, 2, 3),),
        "source_0": ((0, 1), (2, 3)),
        "source_1": ((0, 2), (1, 3)),
        "unordered": ((0,), (1, 2), (3,)),
        "ordered": ((0,), (1,), (2,), (3,)),
    }
    t, u, both = audit["resolution"]
    require(
        u != "none"
        and 0 <= audit["error"] < 1e-10
        and 0 <= audit["change"] <= 1
        and set(audit["native"]) == set(cells_order),
        name,
    )
    for key in cells_order:
        r = audit["native"][key]
        require(
            all(
                r[k] == cells[key][k]
                for k in ("bytes", "work", "dropped", "training", "prediction")
            ),
            name,
        )

    def code(status):
        return {frozenset((i, j)) for g in groups[status] for i in g for j in g}

    require(code(both) == code(t) & code(u), name)
    train, obs = [
        [cells[k][s] for k in cells_order] for s in ("training", "prediction")
    ]
    full = [x + y for x, y in zip(train, obs, strict=True)]
    for status, x, odds in zip(
        (t, u, both), (train, obs, full), audit["log_odds"], strict=True
    ):
        require(
            abs(odds - (x[2] - x[1])) < 1e-10
            and all(
                max(x[i] for i in g) - min(x[i] for i in g) < 1e-10
                for g in groups[status]
            ),
            name,
        )
    priors = (5, 3, 3, 5)
    for tag, stage, log in (("cut", "training", train), ("joint", "prediction", full)):
        y = audit[tag]
        require(
            len(y["logs"]) == 4
            and all(
                abs(a - b) < 1e-10
                for a, b in zip(
                    y["logs"], cells["hierarchical"][stage + "_logs"], strict=True
                )
            )
            and 0 <= y["mean_width"] <= y["max_width"] + 1e-10
            and y["max_width"] <= 1
            and len(y["dropped"]) == 3
            and all(type(v) is int and v >= 0 for v in y["dropped"]),
            name,
        )
        samples = []
        for ids in product(*groups[t]):
            masses = [sum(priors[j] for j in g) for g in groups[t]]
            peak = max(log[i] for i in ids)
            w = [p * math.exp(log[i] - peak) for p, i in zip(masses, ids, strict=True)]
            samples.append(
                [
                    math.fsum(a * axes[i][k] for a, i in zip(w, ids, strict=True))
                    / math.fsum(w)
                    for k in range(3)
                ]
            )
        require(
            y["vertices"] == len(samples)
            and (len(samples) > 1 or y["max_width"] < 1e-10),
            name,
        )
        for k, (lo, hi, mean) in enumerate(zip(*y["bounds"], y["mean"], strict=True)):
            require(
                abs(lo - min(x[k] for x in samples)) < 1e-10
                and abs(hi - max(x[k] for x in samples)) < 1e-10
                and lo - 1e-10 <= mean <= hi + 1e-10
                and abs(
                    mean
                    - math.fsum(
                        math.exp(z) * a[k] for z, a in zip(y["logs"], axes, strict=True)
                    )
                )
                < 1e-10,
                name,
            )
    tv = (
        math.fsum(
            abs(math.exp(x) - math.exp(y))
            for x, y in zip(audit["cut"]["logs"], audit["joint"]["logs"], strict=True)
        )
        / 2
    )
    require(abs(tv - audit["tv"]) < 1e-10 and audit["change"] <= tv + 1e-10, name)


def source_study(data: dict) -> None:
    """Verify all 24 fixed-grid feedback contrasts and the original vetoes."""
    source_controls(data)
    totals = [0, 0, 0, 0, 0, 0]
    for name in sorted(RESOLUTION_PANELS):
        r = data[name]
        prior = data[name.replace("resolution_", "nested_", 1)]
        require(
            r["protocol"] == "K3"
            and set(r["audit"]) == {"first", "second"}
            and r["worker"]["verified"] is True
            and all(
                r[k] == prior[k]
                for k in (
                    "dataset",
                    "frame",
                    "selection",
                    "training",
                    "roster",
                    "units",
                    "universe",
                    "folds",
                    "stream",
                    "resamples",
                )
            ),
            name,
        )
        count = r["scores"]["splink"]
        totals[0] += count["n"]
        totals[1] += count["positive"]
        comparisons = {}
        expected = {"splink", "prevalence"}
        for axis in ("first", "second"):
            expected_design = {
                "dblp-acm": ["unordered", "ordered", "ordered"],
                "amazon-google": ["ordered"] * 3,
                "abt-buy": ["ordered"] * 3,
            }.get(r["dataset"], ["source_0"] * 3)
            require(r["audit"][axis]["resolution"] == expected_design, name)
            source_update(name, r["audit"][axis], prior["audit"][axis]["cells"])
            cut = axis + "_cut"
            joint = axis + "_joint"
            expected.update((cut, joint))
            comparisons[cut + "_minus_joint"] = (cut, joint, 1.0)
            for tag, scale in (("", 1.0), ("_2pct", 1.02), ("_5pct", 1.05)):
                comparisons[cut + "_minus_splink" + tag] = (cut, "splink", scale)
            x = r["scores"][cut]
            require(
                x["n"] == count["n"]
                and x["positive"] == count["positive"]
                and 0 <= x["ece"] <= 1
                and 0 <= x["average_precision"] <= 1,
                name,
            )
            totals[2] += 1
            totals[3] += x["slope"] is not None and 0.9 <= x["slope"] <= 1.1
            totals[4] += all(x[m] <= 1.02 * count[m] for m in ("brier", "log_loss"))
            totals[5] += all(
                r["differences"][cut + "_minus_splink_2pct"][m]["interval"][1] <= 0
                for m in ("brier", "log_loss")
            )
        for current, previous in (
            ("prevalence", "prevalence"),
            ("splink", "splink"),
            ("first_joint", "first_hierarchical"),
            ("second_joint", "second_hierarchical"),
        ):
            for m in ("brier", "log_loss"):
                require(
                    abs(r["scores"][current][m] - prior["scores"][previous][m]) < 1e-10
                    and all(
                        abs(x - y) < 1e-10
                        for x, y in zip(
                            r["intervals"][current][m]["interval"],
                            prior["intervals"][previous][m]["interval"],
                            strict=True,
                        )
                    ),
                    name,
                )
        require(
            expected == set(r["scores"]) == set(r["intervals"])
            and len(comparisons) == 8
            and comparisons.keys() == r["points"].keys() == r["differences"].keys(),
            name,
        )
        for tag, (x, y, mult) in comparisons.items():
            for m in ("brier", "log_loss"):
                require(
                    abs(
                        r["points"][tag][m]
                        - (r["scores"][x][m] - mult * r["scores"][y][m])
                    )
                    < 1e-10,
                    name,
                )
        for item in (*r["intervals"].values(), *r["differences"].values()):
            require(set(item) == {"brier", "log_loss"}, name)
            for values in item.values():
                lo, hi = values["interval"]
                require(
                    values["valid"] == 2000
                    and math.isfinite(lo)
                    and math.isfinite(hi)
                    and lo <= hi,
                    name,
                )
    require(totals == [822682, 2206, 24, 0, 2, 0], "K3 totals")


def continuous_sources(data: dict) -> None:
    """Check all paired prediction strata, including off-grid or unidentified cases."""
    oracle = data["general_continuous_oracle"]
    r = data["general_continuous_recovery"]
    require(
        oracle["sizes"] == [1, 256, 1, 1, 1, 1, 1]
        and oracle["points"] == [0.25, 0.35, 0.5, 0.65, 0.75],
        "K4 oracle",
    )
    for record in (oracle, r):
        errors = record["errors"]
        lost = record["underflow"]
        require(
            record["protocol"] == "K4"
            and {
                "full_evidence",
                "full_state_evidence",
                "split",
                "mixed_split",
                "joint",
                "margins",
            }
            <= errors.keys()
            and all(0 <= x < 1e-10 for x in errors.values()),
            "K4 precision",
        )
        require(
            all(type(v) is int and v >= 0 for v in lost.values())
            and all(
                k in lost and k + "_division" in lost
                for k in ("full_nodes", "split_nodes", "grid_cells", "hyperstates")
            )
            and all(
                lost[k] == 0
                for k in (
                    "tails",
                    "conditional_tails",
                    "prediction",
                    "hyperweights",
                    "grid_endpoints",
                    "grid_cells_division",
                    "hyperstates_division",
                )
            ),
            "K4 required support",
        )
        require(
            len(json.dumps(record, allow_nan=False).encode()) + 1 <= 262144,
            "K4 aggregate",
        )
    require(
        {
            "direct_grid",
            "expansion",
            "expansion_state",
            "beta",
            "reversal",
            "predictive",
            "prior",
        }
        <= oracle["errors"].keys()
        and oracle["underflow"]["beta_tails"] == 0
        and r["underflow"]["outcomes"] == 0,
        "K4 references",
    )
    truths = [*product((0.25, 0.75), repeat=2), (0.35, 0.65), (0.65, 0.35), (0.5, 0.5)]
    require(
        r["replicates"] == 1000
        and r["worker"]["verified"] is True
        and len(r["rows"]) == 21,
        "K4 recovery",
    )
    for row, (truth, m) in zip(r["rows"], product(truths, (16, 128, 512)), strict=True):
        require(row["m"] == m and row["truth"] == list(truth), "K4 design")
        for arm in ("grid", "continuous"):
            fit = row[arm]
            spec = arm == "continuous" or truth in truths[:4]
            require(
                fit["specified"] is spec
                and len(fit["order"]) == 3
                and sum(fit["order"]) == 1000
                and all(type(n) is int and n >= 0 for n in fit["order"]),
                "K4 order",
            )
            arrays = [
                fit[k]
                for k in (
                    "bias",
                    "sample_sd",
                    "rmse",
                    "posterior_sd",
                    "standardized",
                    "covered",
                )
            ]
            require(all(len(x) == 2 for x in arrays), "K4 sources")
            for bias, sd, rmse, uncertainty, std, n in zip(*arrays, strict=True):
                require(
                    0 <= sd <= 1
                    and 0 <= rmse <= 1
                    and 0 < uncertainty <= 0.5
                    and type(n) is int
                    and 0 <= n <= 1000
                    and math.isclose(
                        rmse**2, bias**2 + 0.999 * sd**2, rel_tol=1e-10, abs_tol=1e-15
                    ),
                    "K4 scale",
                )
                require(
                    (sd == 0 and std is None)
                    or (sd > 0 and math.isclose(std, abs(bias / sd), rel_tol=1e-10)),
                    "K4 bias",
                )
            z = fit["standardized"]
            median = None if None in z else sum(z) / 2
            passes = (
                spec
                and median is not None
                and median < 0.15
                and all(900 <= n <= 980 for n in fit["covered"])
            )
            require(fit["median"] == median and fit["screen"] is passes, "K4 screen")
        require(set(row["forecast"]) == {"00", "01", "11"}, "K4 predictions")
        for pair in row["forecast"].values():
            values = [
                pair["known"],
                pair["grid"]["loss"],
                pair["continuous"]["loss"],
                pair["delta"],
                pair["se"],
            ]
            require(all(len(x) == 2 for x in values), "K4 losses")
            for arm in ("grid", "continuous"):
                require(
                    0 <= pair[arm]["tv"] <= 1 and 0 <= pair[arm]["margin"] < 1e-10,
                    "K4 distributions",
                )
            for true, grid, estimate, diff, se in zip(*values, strict=True):
                require(
                    0 < true <= min(grid, estimate) + 1e-10
                    and abs(estimate - grid - diff) < 1e-10
                    and se >= 0,
                    "K4 risk",
                )


def transfer_controls(data: dict) -> None:
    """Check all continuous estimates, K3 reductions and paired contrasts."""
    oracle = data["general_transfer_oracle"]
    require(
        oracle["protocol"] == "K5_oracle"
        and [oracle[k] for k in ("cases", "partitions", "rates")] == [14, 11453, 812]
        and {
            "emission",
            "prior",
            "posterior",
            "fixed_T",
            "fixed_U",
            "fixed_log",
            "pair_log",
            "cut_log",
            "K4_evidence",
            "permute_log",
            "swap_log",
            "integrated_log",
        }
        <= oracle["errors"].keys()
        and all(0 <= x < 1e-10 for x in oracle["errors"].values()),
        "transfer oracle",
    )
    totals = [0] * 6
    for name in sorted(TRANSFER_PANELS):
        r = data[name]
        fourth = r["frame"] == "fourth"
        require(
            r["protocol"] == "K5"
            and r["worker"]["verified"] is True
            and "transfer_" + r["frame"] + "_" + r["dataset"].replace("-", "_") == name
            and len((ROOT / (name + ".jsonl")).read_bytes()) <= 262144,
            name,
        )
        previous = data[
            name.replace("transfer_", "resolution_", 1).replace("fourth", "original")
        ]
        require(r["stream"] == previous["stream"] + (300 if fourth else 0), name)
        if r["refusal"] is not None:
            require(
                fourth and r["refusal"] == "insufficient_support" and "fields" not in r,
                name,
            )
            continue
        require(
            r["resamples"] == 2000
            and r["training"] == previous["training"]
            and r["universe"] == previous["universe"]
            and r["selection"] == previous["selection"]
            and set(r["fields"]) == {"first", "second"}
            and all(
                r["folds"][k] == previous["folds"][k]
                for k in ("dictionary", "labelled")
            )
            and (
                fourth or all(r[k] == previous[k] for k in ("roster", "units", "folds"))
            ),
            name,
        )
        test = r["folds"]["test"]
        require(
            0 < test["positive"] < test["pairs"]
            and test["rows"] == r["roster"] <= 512
            and test["units"] == r["units"],
            name,
        )
        i = 3 if fourth else 0
        totals[i] += 1
        totals[i + 1] += test["pairs"]
        totals[i + 2] += test["positive"]
        for axis, v in r["fields"].items():
            transfer_fit(v, test, name)
            a = v["audit"]
            train = r["folds"]["labelled"]["sources"]
            require(
                a["orders"] == [max(8, 2 * ((k + 7) // 4)) for k in train]
                and max(a["orders"]) + 8 <= 266
                and abs(a["log_training"] - r["background"]["training"] - a["training"])
                < 1e-10
                and all(0 <= x < 1e-10 for x in a["errors"].values())
                and all(type(x) is int and x >= 0 for x in a["underflow"].values()),
                name,
            )
            low, high = a["cells"]
            c = a["charges"]
            require(
                1 <= low <= 16
                and low <= high <= 64
                and 5 + low + high == c["calls"] <= 85
                and c["bytes"] <= 268435456
                and c["work"] <= c["calls"] * 60_000_000_000
                and len(c["dropped"]) == 3
                and min(c["dropped"]) >= 0,
                name,
            )
            m = a["moments"]
            for j in range(2):
                require(
                    0 < m["mean"][j] < 1
                    and 0 < m["sd"][j] < 0.5
                    and abs(m["sd"][j] ** 2 - m["covariance"][j][j]) < 1e-10,
                    name,
                )
                for k in range(2):
                    require(
                        abs(
                            m["second"][j][k]
                            - m["mean"][j] * m["mean"][k]
                            - m["covariance"][j][k]
                        )
                        < 1e-10,
                        name,
                    )
            left, right = a["residuals"]
            diff = [[left[j][k] - right[j][k] for k in range(2)] for j in range(2)]
            for (x, y), (z, w) in (left, right, diff, m["covariance"]):
                require(
                    abs(y - z) < 1e-10
                    and min(x, w) >= -1e-10
                    and x * w - y * z >= -1e-10,
                    name,
                )
            if not fourth:
                control = previous["audit"][axis]["native"]
                require(set(a["native"]) == set(control), name)
                for k, x in a["native"].items():
                    require(
                        all(x[j] == control[k][j] for j in ("bytes", "work", "dropped"))
                        and all(
                            abs(x[j] - control[k][j]) < 1e-10
                            for j in ("training", "prediction")
                        ),
                        name,
                    )
                for new, old in (
                    ("grid", axis + "_cut"),
                    ("prevalence", "prevalence"),
                    ("splink", "splink"),
                ):
                    for key in ("brier", "log_loss"):
                        require(
                            abs(v["scores"][new][key] - previous["scores"][old][key])
                            < 1e-10,
                            name,
                        )
            for key in ("scores", "intervals"):
                for control in ("prevalence", "splink"):
                    require(v[key][control] == r["fields"]["first"][key][control], name)
    require(totals == [12, 822682, 2206, 3, 124018, 446], "transfer counts")


def transfer_fit(v, test, name):
    scores = v["scores"]
    require(
        set(scores)
        == set(v["intervals"])
        == {
            "grid",
            "grid_pair",
            "coarse",
            "coarse_pair",
            "fine",
            "fine_pair",
            "mean",
            "integrated",
            "prevalence",
            "splink",
        },
        name,
    )
    for x in scores.values():
        require(
            x["n"] == test["pairs"]
            and x["positive"] == test["positive"]
            and 0 <= x["ece"] <= 1
            and 0 <= x["average_precision"] <= 1,
            name,
        )
    contrasts = {
        k + "_minus_" + k + "_pair": (k, k + "_pair", 1)
        for k in ("grid", "coarse", "fine")
    }
    for k in ("grid", "mean", "coarse"):
        contrasts["fine_minus_" + k] = ("fine", k, 1)
    for k in ("grid_pair", "integrated"):
        contrasts["fine_pair_minus_" + k] = ("fine_pair", k, 1)
    for k in ("fine", "integrated"):
        for suffix, scale in (("", 1.0), ("_2pct", 1.02), ("_5pct", 1.05)):
            contrasts[k + "_minus_splink" + suffix] = (k, "splink", scale)
    require(
        len(contrasts) == 14
        and v["differences"].keys() == v["points"].keys() == contrasts.keys(),
        name,
    )
    for tag, (x, y, scale) in contrasts.items():
        for key in ("brier", "log_loss"):
            require(
                abs(v["points"][tag][key] - (scores[x][key] - scale * scores[y][key]))
                < 1e-10,
                name,
            )
    for item in (*v["intervals"].values(), *v["differences"].values()):
        require(set(item) == {"brier", "log_loss"}, name)
        for values in item.values():
            lo, hi = values["interval"]
            require(
                values["valid"] == 2000
                and math.isfinite(lo)
                and math.isfinite(hi)
                and lo <= hi,
                name,
            )


def set_truth_controls(data: dict) -> None:
    name = "general_truth_oracle"
    r = data[name]
    require(
        r["protocol"] == "T1_oracle"
        and r["support_checks"] == 100
        and r["partitions"] == 5294
        and r["seed"] == 20270111
        and len(r["errors"]) == 15
        and all(0 <= v < 1e-10 for v in r["errors"].values()),
        name,
    )
    contrasts = r["controlled"]
    require(
        contrasts["single"]["multiple"] < contrasts["multiple"]["multiple"]
        and contrasts["multiple"]["tie"] is True
        and contrasts["error"]["changed"] < contrasts["change"]["changed"]
        and contrasts["error"]["disagrees"] > contrasts["change"]["disagrees"]
        and contrasts["unchecked"]["tie"] is True
        and contrasts["unchecked"]["disagrees"] is None
        and abs(contrasts["unchecked"]["link"] - 1 / 3) < 1e-10,
        name,
    )

    name = "general_truth_comparison"
    t = data[name]
    require(
        t["protocol"] == "T2"
        and t["seed"] == r["seed"]
        and (t["rows"], t["trajectories"], t["scenarios"], t["query_count"])
        == (8, 4, 2, 28)
        and (t["rust_chain_count"], t["rust_retained_draws"], t["rust_total_sweeps"])
        == (24, 24576, 36864)
        and t["budget_per_rust_method"] == r["comparison"]["budget"],
        name,
    )
    e = t["exact"]
    require(
        e["partitions"] == 4140
        and e["joint_cells"] == 8280
        and all(
            0 <= e[k] < 1e-10
            for k in ("max_pair_error", "max_partition_error", "max_complement_error")
        )
        and abs(
            e["mean_pair_probability"]
            - r["comparison"]["methods"]["exact"]["mean_pair_probability"]
        )
        < 1e-10,
        name,
    )
    v = t["structured_vi"]
    require(
        v["stationary"] is True
        and 0 < v["iterations"] <= 128
        and 0 < v["elbo_gap"]
        and 0 < v["joint_tv"] <= 1
        and 0 < v["max_pair_error"] <= 1,
        name,
    )
    require(
        set(t["rust"])
        == {
            "auxiliary",
            "partial",
            "collapsed",
            "uniform_split",
            "guided_split",
            "indexed_collapsed",
        },
        name,
    )
    for kernel, record in t["rust"].items():
        d = record["diagnostics"]
        require(
            record["retained"] == 4096
            and 0 < record["work"] <= 100_000_000_000
            and 0 < record["reserved_bytes"] <= 536870912
            and d["status"] == "indeterminate"
            and d["required"] == 33
            and d["failed"] == d["tail_missing"] > 0
            and d["tail_missing"] + d["tail_available"] == 33
            and 0 <= record["mean_pair_error"] <= record["max_pair_error"] <= 1
            and record["guides"] == (8 if kernel == "guided_split" else 0)
            and record["proposed_merges"] + record["proposed_splits"]
            == (6144 if kernel.endswith("_split") else 0),
            kernel,
        )
    s = t["smc"]
    require(
        s["distinct_orders"]
        == s["paired_trials"]
        == s["natural"]["runs"]
        == s["permuted"]["runs"]
        == 24
        and s["particles_per_run"] == 1024
        and s["particle_updates_per_arm"] == 196608
        and s["resampling_stages_per_arm"] == 168
        and 0 <= s["max_exact_permutation_error"] < 1e-10,
        name,
    )
    for metric, interval in s["paired_differences"].items():
        a, b = (s[k]["across_seeds"][metric]["mean"] for k in ("permuted", "natural"))
        require(
            abs(a - b - interval["mean"]) < 1e-10
            and interval["interval95"][0]
            <= interval["mean"]
            <= interval["interval95"][1],
            metric,
        )
    for n in (504, 864, 4096):
        name = f"truth_scale_{n}"
        o = data[name]
        h, d = o["worker"], o["diagnostics"]
        require(
            o["protocol"] == "T1_scale"
            and o["n"] == n
            and o["status"] == "computed"
            and o["method"] == "indexed_collapsed"
            and o["draws"] == 4096
            and o["budget"] == r["comparison"]["budget"]
            and o["reports_per_long_entity"] == 320
            and o["queries"] == o["sources"] == o["fields"] == 16
            and h["verified"] is True
            and h["online"] == h["cpus"] == 8
            and h["guest_physical_bytes"] == 32 * 2**30
            and o["reference_pass"] is True
            and 0 < o["seconds"]["total"] <= 1800
            and 0 < o["usage"]["max_rss_kib"] <= 16 * 2**20
            and d["status"] == "indeterminate"
            and d["monitored"] == 21
            and d["unmonitored"] == 0
            and d["constant"] > 0,
            name,
        )
        cond = o["conditional_comparison"]
        emp = o["empirical_diagnostic"]
        require(
            cond["positive"] == emp["positive"]
            and cond["prior"] == emp["prior"]
            and abs(cond["prior"]["mean_probability"] - 1 / (1 + n)) < 1e-12
            and cond["posterior"]["impossible"] == 0
            and math.isfinite(cond["posterior"]["log_loss"])
            and (emp["posterior"]["log_loss"] == "infinite")
            == (emp["posterior"]["impossible"] > 0),
            name,
        )


def audited_instruments(data: dict) -> None:
    name = "general_truth_recovery"
    r = data[name]
    cases = r["status_counts"]
    c = r["cost"]
    require(
        r["protocol"] == "T3"
        and r["study"] == "stage_recovery"
        and r["seed"] == 20270111
        and r["repetitions"] == sum(r["state_counts"]) == 1000
        and r["opportunities_per_branch"] == [64, 160, 400]
        and cases["unidentified"] == 4000
        and cases["no_trials"] == 4000 + r["extra_no_trials"]
        and sum(cases.values()) == 20000
        and c["intervals"] == cases["audited"]
        and 0 < c["stage_trials"] <= 2496000
        and c["state_updates"] == 2 * c["stage_trials"]
        and c["inversion_terms"] == 240 * c["intervals"]
        and c["residual_terms"] == 4 * c["intervals"]
        and c["elapsed_seconds"] <= 600
        and c["linux_peak_rss_kib"] <= 4 * 2**20
        and len(r["max_errors"]) == 7
        and all(0 <= x < 1e-10 for x in r["max_errors"].values()),
        name,
    )
    rows = r["rates"]
    require(
        len(rows) == 12
        and {(t["source"], t["stage"]) for t in rows}
        == set(
            product(
                range(3), ("sensitivity", "specificity", "omission", "introduction")
            )
        )
        and sum(t["eligible_repetitions"] for t in rows) == cases["audited"],
        name,
    )
    for t in rows:
        k = t["eligible_repetitions"]
        require(
            990 <= k <= 1000
            and 0.9 <= t["coverage"] <= 0.98
            and t["coverage_pass"] is True
            and abs(t["covered"] / k - t["coverage"]) < 1e-10
            and abs(t["signed_error"] - t["mean_estimate"] + t["mean_truth"]) < 1e-10
            and abs(t["variance_minus_mse"] - t["mean_variance"] + t["mse"]) < 1e-10
            and 0 < t["mean_width"] < 1,
            name,
        )
    require(
        r["screen"]["status"] == "passed" and r["screen"]["coverage_pass"] is True, name
    )
    for key in ("bias_m4", "bias_paired"):
        sample = sorted(t[key] for t in rows)
        median = (sample[5] + sample[6]) / 2
        require(
            0 <= median < 0.15 and abs(median - r["screen"]["median_" + key]) < 1e-10,
            name,
        )

    name = "general_truth_transfer"
    q = data[name]
    require(
        q["protocol"] == "T3_transfer"
        and q["status"] == "computed"
        and q["seed"] == r["seed"]
        and q["panels"] == q["audits"] == 1000
        and q["solves"] == 2000
        and q["training_on_test"] is False
        and q["conditional_mean_approximation"] is True
        and 0 < q["seconds"] <= 600
        and 0 < q["stage_trials"] <= 256000
        and q["max_stage_trials"] * 2 == q["max_stage_updates"] <= 512
        and q["max_weight_error"] < 1e-10
        and len(q["max_oracle_errors"]) == 13
        and all(0 <= v < 1e-10 for v in q["max_oracle_errors"].values())
        and q["empty_anchor"] + q["missing_anchor"] <= 1000
        and set(q["endpoints"]) == {"links", "multiple", "changed", "disagrees"},
        name,
    )
    for outcome, v in q["endpoints"].items():
        n = 1000 - (q["missing_anchor"] if outcome == "disagrees" else 0)
        require(
            v["panels"] == n
            and v["trials"] == n * (15 if outcome == "links" else 1)
            and 0 < v["positive"] < v["trials"]
            and v["impossible"] == {"baseline": 0, "transfer": 0},
            outcome,
        )
        for k in ("brier", "log_loss", "forecast"):
            result = v[k]
            d = result["transfer_minus_baseline"]
            require(
                abs(result["transfer"]["mean"] - result["baseline"]["mean"] - d["mean"])
                < 1e-10,
                outcome,
            )
            for record in result.values():
                lo, hi = record["ci95"]
                require(
                    record["status"] == "estimated"
                    and record["sd"] > 0
                    and lo < record["mean"] < hi
                    and abs(lo + hi - 2 * record["mean"]) < 1e-10,
                    outcome,
                )


def reseating_oracle(data: dict) -> None:
    name = "general_truth_reseat_oracle"
    test = data[name]
    require(
        test["protocol"] == "T5_oracle"
        and test["paths_per_scenario"] == 4**8
        and test["partitions_per_scenario"] == 4140
        and test["scenarios"] == 2
        and test["seed"] == 20270111
        and test["budget_per_arm"]
        == data["general_truth_comparison"]["budget_per_rust_method"]
        and test["diagnostic_status"] == "indeterminate"
        and set(test["arms"]) == {"mep", "dp"},
        name,
    )
    for arm, theta in (("mep", 8), ("dp", 1)):
        row = test["arms"][arm]
        errors = row["deterministic_errors"]
        sample = row["sample"]
        d = sample["diagnostics"]
        require(
            row["theta"] == theta
            and 0
            < row["exact_mean_pair"]
            <= row["exact_max_pair"]
            <= row["ceiling"] + 1e-10
            and 0 < row["max_conditional"] <= row["ceiling"] + 1e-10
            and set(errors)
            == {
                "emission_prior",
                "emission_weight",
                "emission_log_mass",
                "paths_log_evidence",
                "paths_history",
                "paths_scenarios",
                "paths_pairs",
                "exact_log_evidence",
                "exact_partition",
                "exact_pairs",
                "anchor_history",
                "anchor_membership",
                "anchor_multiple",
                "anchor_changed",
                "anchor_disagrees",
                "sample_emission_prior",
                "sample_emission_weight",
                "sample_emission_log_mass",
                "sample_relative_log_targets",
            }
            and all(0 <= error < 1e-10 for error in errors.values())
            and sample["retained"] == 4096
            and 0 < sample["work"] <= test["budget_per_arm"]["work"]
            and 0 < sample["reserved_bytes"] <= test["budget_per_arm"]["bytes"]
            and d["status"] == "indeterminate"
            and d["required"] == 33
            and d["failed"] >= d["tail_missing"] > 0
            and all(
                d[k + "_missing"] + d[k + "_available"] == 33
                for k in ("rank", "folded", "bulk", "tail", "mcse")
            ),
            name,
        )
        for stats in (sample, sample["conditional"]):
            require(0 <= stats["mean_pair_error"] <= stats["max_pair_error"] <= 1, arm)


def reseating_contrasts(old: dict, new: dict) -> dict:
    """Descriptive T5 minus T4 contrasts on one common population and prior."""

    def measures(r: dict) -> dict:
        pooled = r["overlap"]["global"]
        recall = [s["recall"] for s in r["overlap"]["chains"]]
        d = r["diagnostics"]
        values = {
            k: pooled[k]
            for k in ("tp", "fp", "tn", "fn", "precision", "recall", "binder")
        }
        for k in (
            "true_long",
            "true_short",
            "false_long_long",
            "false_long_short",
            "false_short_short",
        ):
            values[k] = pooled[k]["rate"]
        values["chain_recall_range"] = max(recall) - min(recall)
        for k in ("constant", "valid", "max_conditional_gap", "max_empirical_gap"):
            values[k] = d[k]
        for k in ("rank", "folded", "bulk", "tail", "mcse"):
            for key in ("defined", "max", "min"):
                values[f"{k}_{key}"] = d[k][key]
        values["peak_rss_kib"] = r["usage"]["max_rss_kib"]
        values["cpu_seconds"] = r["usage"]["cpu_seconds"]
        values.update({k + "_seconds": v for k, v in r["seconds"].items()})
        return values

    baseline, candidate = measures(old), measures(new)
    require(candidate.keys() == baseline.keys(), "T5 metrics")
    return {
        label: None if x is None or baseline[label] is None else x - baseline[label]
        for label, x in candidate.items()
    }


def population_coassignment(data: dict, *, reseated: bool = False) -> dict:
    contrasts = {}
    prefix = "truth_reseating" if reseated else "truth_population"
    for n, long_count, short_count in ((504, 1, 92), (864, 1, 272), (4096, 6, 1088)):
        a, b = (data[f"{prefix}_{n}_{k}"] for k in ("mep", "dp"))
        name = f"population {n}"
        common = a["input_sha256"]
        require(common == b["input_sha256"] and len(bytes.fromhex(common)) == 32, name)
        control = data[f"truth_scale_{n}"]
        if not reseated:
            require(a["diagnostics"] == control["diagnostics"], name)
        pairs = {
            "true_long": long_count * math.comb(320, 2),
            "true_short": short_count,
            "false_long_long": math.comb(long_count, 2) * 320**2,
            "false_short_short": math.comb(short_count, 2) * 4,
            "false_long_short": 640 * long_count * short_count,
        }
        total = math.comb(n, 2)
        positive = pairs["true_long"] + pairs["true_short"]
        require(sum(pairs.values()) == total, name)
        for arm, r in (("mep", a), ("dp", b)):
            h = r["worker"]
            require(
                r["n"] == n
                and r["arm"] == arm
                and r["status"] == "computed"
                and r["draws"] == 4096
                and r["queries"] == 16
                and r["guides"] == (200000 if n == 4096 else 8000)
                and r["budget"] == control["budget"]
                and h["verified"] is True
                and h["online"] == h["cpus"] == 8
                and h["guest_physical_bytes"] == 32 * 2**30
                and r["reference_pass"] is True
                and 0 < r["seconds"]["total"] <= 1800
                and 0 < r["usage"]["max_rss_kib"] <= 16 * 2**20
                and r["diagnostics"]["status"] == "indeterminate"
                and r["diagnostics"]["monitored"] == 21
                and r["diagnostics"]["unmonitored"] == 0,
                name,
            )
            if reseated:
                baseline = data[f"truth_population_{n}_{arm}"]
                work, space = r["reservation"]
                require(
                    r["protocol"] == "T5_reseating"
                    and r["method"] == "trajectory_reseat"
                    and r["origin"] == "set_trajectory_reseat_v1"
                    and 0 < work <= r["budget"]["work"]
                    and 0 < space <= r["budget"]["bytes"]
                    and 0 < r["max_conditional"] <= r["bound"]["link_ceiling"] + 1e-10
                    and all(
                        r[k] == baseline[k]
                        for k in (
                            "input_sha256",
                            "budget",
                            "selection",
                            "bound",
                            "queries",
                            "guides",
                            "draws",
                        )
                    )
                    and r["diagnostics"]["tail"]["defined"] < 21,
                    name,
                )
                contrasts[f"{n}_{arm}"] = reseating_contrasts(baseline, r)
            else:
                require(
                    r["protocol"] == "T4_population"
                    and r["method"] == "indexed_collapsed"
                    and r["reservation"] == control["reservation"],
                    name,
                )
            family, parameter, theta = (
                ("mep-v1", "lambda_ppm", n)
                if arm == "mep"
                else ("ep-v1", "theta_ppm", 1)
            )
            require(
                r["selection"]
                == {
                    "profile": "custom_partition_model",
                    "prior": {"family": family, parameter: 1000000, "discount_ppm": 0},
                },
                name,
            )
            bound = r["bound"]
            smallest = math.exp(-0.15) / (
                2 * math.exp(-0.15) + math.exp(0.35) + math.exp(0.20)
            )
            require(
                bound["theta"] == theta
                and abs(bound["minimum_mass"] - smallest) < 1e-10
                and abs(bound["link_ceiling"] - 1 / (1 + theta * smallest)) < 1e-10,
                name,
            )
            pooled = r["overlap"]["global"]
            chains = r["overlap"]["chains"]
            require(len(chains) == 4, name)
            for summary, draws in [(pooled, 4096)] + [(s, 1024) for s in chains]:
                for label, count in pairs.items():
                    cell = summary[label]
                    mean = cell["mean"]
                    require(
                        cell["pairs"] == count
                        and 0 <= mean <= count
                        and (mean * draws).is_integer(),
                        name,
                    )
                    if count:
                        require(abs(cell["rate"] - mean / count) < 1e-10, name)
                    else:
                        require(cell["rate"] is None, name)
                hit = summary["true_long"]["mean"] + summary["true_short"]["mean"]
                false = sum(summary[k]["mean"] for k in pairs if k.startswith("false_"))
                require(
                    summary["tp"] == hit
                    and summary["fp"] == false
                    and summary["fn"] == positive - hit
                    and summary["tn"] == total - positive - false
                    and abs(summary["recall"] - hit / positive) < 1e-10
                    and abs(summary["binder"] - (positive - hit + false) / total)
                    < 1e-10,
                    name,
                )
                if hit + false:
                    require(
                        abs(summary["precision"] - hit / (hit + false)) < 1e-10, name
                    )
                else:
                    require(summary["precision"] is None, name)
            for label in pairs:
                require(
                    pooled[label]["mean"] * 4 == sum(c[label]["mean"] for c in chains),
                    name,
                )

    return contrasts


if __name__ == "__main__":
    reports = snapshot()
    design(reports)
    literal(reports)
    retrieval(reports)
    groups(reports)
    recovery(reports)
    orbits(reports)
    forests(reports)
    tokens(reports)
    fitted_copy(reports)
    conditional(reports)
    learning(reports)
    subset(reports)
    sample_risk(reports)
    pair_condition(reports)
    independent(reports)
    collision(reports)
    key_study(reports)
    nested_study(reports)
    source_study(reports)
    continuous_sources(reports)
    transfer_controls(reports)
    population_coassignment(reports)
    reseating_oracle(reports)
    contrasts = population_coassignment(reports, reseated=True)
    require(len(contrasts) == 6, "T5 comparisons")
    print(json.dumps({"T5_minus_T4": contrasts}, allow_nan=False, sort_keys=True))
    audited_instruments(reports)
    set_truth_controls(reports)
