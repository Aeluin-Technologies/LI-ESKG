#!/usr/bin/env python3
"""Check common scientific pins and reproduce the recorded abstention decisions."""

import json
import math
from pathlib import Path

ROOT = Path("docs/latent/evidence")
PANELS = {"sn", "restaurant", "known", "pairs", "triples"}
KERNELS = {"auxiliary", "partial", "collapsed", "uniform_split", "guided_split"}


def reject(value: str) -> None:
    raise ValueError(value)


def rows(name: str):
    for line in (ROOT / (name + ".jsonl")).read_text().splitlines():
        yield json.loads(line, parse_constant=reject)


def eligible(d):
    return (
        all(v is not None and math.isfinite(v) for v in d.values())
        and 0 < d["rhat"] < 1.01
        and min(d["bulk"], d["tail"]) >= 400
    )


def main() -> None:
    panels = {p["panel"]: p for p in rows("channels")}
    assert panels.keys() == PANELS
    for p in panels.values():
        assert p["min_pair_mass"] >= 0.2 / p["pairs"] - 1e-15
        assert p["global_hit"] == p["positive"] / p["pairs"]
        assert p["missed_by_hard_agreement"] <= p["positive"]
    keys = set()
    pins = {}
    for run in rows("chains"):
        panel = run["panel"]
        source = panels[panel]
        assert source["pin"] == run["pin"] and run["positive"] == source["positive"]
        assert (
            run["study"] == "categorical-redraw/v1"
            and run["prior"]["prior"]["family"] == "mep-v1"
        )
        assert math.comb(run["n"], 2) == source["pairs"]
        budget = run["budget"]
        count = budget["draws"]
        k = (panel, run["kernel"], count)
        assert k not in keys
        keys.add(k)
        assert [budget["burn"], budget["seed"]] == {
            256: [128, 715103],
            1024: [256, 631483],
        }[count]
        assert budget["chains"] == 4 and count == 64 * run["stride"]
        assert run["bytes"] <= budget["bytes"] and run["work"] <= budget["work"]
        config = (budget, run["prior"], run["channels"], run["bytes"], run["work"])
        assert config == pins.setdefault((panel, count), config)
        total = 4 * (budget["burn"] + count) if run["kernel"].endswith("split") else 0
        assert sum(run["proposals"]) == total
        assert all(
            0 <= a <= p for a, p in zip(run["accepted"], run["proposals"], strict=True)
        )
        d = run["diagnostics"]
        assert set(d["scalars"]) == {"largest", "entities", "log_target"}
        assert 12 <= len(d["pairs"]) <= 24 and len(
            {p["key"] for p in d["pairs"]}
        ) == len(d["pairs"])
        assert all(0 <= p["key"] < source["pairs"] for p in d["pairs"])
        assert max(p["gap"] for p in d["pairs"]) == d["raw_max"]
        ok = (
            all(map(eligible, d["scalars"].values()))
            and max(d["conditional_max"], d["raw_max"]) <= 0.10
        )
        ok = ok and all(
            eligible(p["stats"]) and 0 < p["stats"]["mcse"] <= 0.025 for p in d["pairs"]
        )
        assert run["passes"] == ok
        m = run["metrics"]
        assert m["draws"] == 256 and m["probability"]["valid"] >= 490
        assert sum(x[2] for x in m["probability"]["reliability"]) == source["pairs"]
        assert set(m["decisions"]) == {"Binder", "asymmetric", "VI", "MAP"}
        for act in m["decisions"].values():
            assert act["abstain"] == (
                not ok
                or act["ties"] != 1
                or act["risk"] is None
                or act["risk"] + 1e-12 >= 0.20
            )
    assert keys == {(p, m, n) for p in PANELS for m in KERNELS for n in (256, 1024)}
    variational = set()
    for r in rows("variational"):
        assert r["pin"] == panels[r["panel"]]["pin"] and r["abstain"]
        assert math.comb(r["n"], 2) == panels[r["panel"]]["pairs"]
        assert (
            r["metrics"]["valid"] >= 490
            and len(r["change"]) == 32
            and len(r["elbo"]) == 33
        )
        assert 0 < r["posterior_remainder"] < 1 and r["seed"] == 814181
        if r["kernel"] == "vi":
            assert all(y >= x - 1e-7 for x, y in zip(r["elbo"], r["elbo"][1:]))
        k = (r["panel"], r["kernel"], r["sticks"] / r["n"])
        assert k not in variational
        variational.add(k)
    assert variational == {
        (p, m, n) for p in PANELS for m in ("vi", "svi") for n in (1, 2)
    }
    oracle = list(rows("oracle"))
    assert {(a["svi"], a["sticks"]) for a in oracle} == {
        (s, k) for s in (False, True) for k in (6, 12)
    }
    assert all(
        a["kl"] >= 0 and 0 <= a["pair_mae"] <= a["pair_max"] <= 1 for a in oracle
    )
    scales = {}
    for line in (ROOT / "scale.txt").read_text().splitlines():
        values = {k: int(v) for k, v in (part.split("=") for part in line.split()[1:])}
        n = values["n"]
        scales.setdefault(n, {})[line.split()[0]] = values
    assert set(scales) == {256, 504, 1024, 2048, 4096}
    for n, item in scales.items():
        g, s = item["GROUP"], item["SCALE"]
        assert g["slots"] == 6 * n * n and g["terms"] * 4 < g["slots"]
        assert g["bytes"] == s["bytes"] + 4096 + 256 * n
    print(
        "Verified 50 chain experiments, 20 variational fits, 5 channel audits and 5 scale comparisons"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    main()
