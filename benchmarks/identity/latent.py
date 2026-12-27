"""One fixed microclustering law, multiple invariant kernels. Linux RBE only."""

import json
import math
import random
import sys
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import arviz as az
import licorne
import numpy as np
from li_splink.bridge import PartitionSpec
from metrics import reference
from population import models
from population_metrics import evaluate
from retrieval import Population, Row, procurement, synthetic
from retrieval_v2 import synthetic_holdout
from retrieval_v3 import restaurant
from stability import F

PANEL_NAMES = ("sn", "restaurant", "pairs", "triples", "known")
KERNELS = ("auxiliary", "partial", "collapsed", "uniform_split", "guided_split")
BUDGET = {
    "chains": 4,
    "draws": 256,
    "burn": 128,
    "seed": 715103,
    "work": 100_000_000_000,
    "bytes": 536_870_912,
}
LAW = "categorical-redraw/v1"


@dataclass(frozen=True)
class Field:
    levels: int
    values: list[int | None]
    redraw_ppm: list[int]

    def wire(self) -> dict[str, object]:
        return {
            "levels": self.levels,
            "values": self.values,
            "redraw_ppm": self.redraw_ppm,
        }


@dataclass(frozen=True)
class Study:
    panel: str
    sources: list[int]
    fields: list[Field]
    prior: PartitionSpec
    base: float
    truth: list[int]

    @property
    def channels(self) -> list[dict[str, object]]:
        return [f.wire() for f in self.fields]

    def pin(self) -> str:
        data = [
            LAW,
            self.panel,
            self.sources,
            self.channels,
            self.prior.wire(),
            self.base,
        ]
        return sha256(
            json.dumps(data, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()


def projection(s: str, k: int) -> int | None:
    """Fixed alphabet. No fitted vocabulary or dependence on the validation rows."""
    return int.from_bytes(sha256(s.encode()).digest()[:8], "big") % k if s else None


def channel_fit(
    values: list[int | None], truth: frozenset[tuple[int, int]], k: int
) -> int:
    """Estimate copy probability from training-pair agreement under a uniform channel."""
    hits = [
        a == b
        for i, j in truth
        if (a := values[i]) is not None and (b := values[j]) is not None
    ]
    if not hits:
        return 950_000
    rate = (sum(hits) + 1) / (len(hits) + 2)
    copy = math.sqrt(max(0.0, (rate - 1 / k) / (1 - 1 / k)))
    return round(1e6 * min(0.95, max(0.05, 1 - copy)))


def columns(rows: tuple[Row, ...]) -> list[tuple[int, list[int | None]]]:
    """Take disjoint supplied fields. Do not duplicate names with derived similarities."""
    values: list[tuple[str, ...]] = []
    for row in rows:
        street = next((x[2:] for x in row.context if x.startswith("0:")), "")
        town = next((x[2:] for x in row.context if x.startswith("1:")), "")
        if not street and not town and len(row.context) == 1:
            town = row.context[0]
        values.append((row.name, row.code, street, town))
    return [
        (k, [projection(x[j], k) for x in values])
        for j, k in enumerate((4096, 128, 1024, 64))
    ]


def known(seed: int = 482017) -> Study:
    """Independent, correctly specified M-EP simulation with two sources."""
    rng = random.Random(seed)
    n = 192
    theta = n * 0.25
    d = 0.5
    sizes: list[int] = []
    truth: list[int] = []
    for _ in range(n):
        weights = [s - d for s in sizes] + [theta + d * len(sizes)]
        z = rng.choices(range(len(weights)), weights=weights)[0]
        if z == len(sizes):
            sizes.append(0)
        sizes[z] += 1
        truth.append(z)
    sources = [rng.randrange(2) for _ in range(n)]
    fields = []
    for k, noise in [
        (48, [90000, 330000]),
        (20, [180000, 280000]),
        (10, [210000, 400000]),
    ]:
        y = [rng.randrange(k) for _ in sizes]
        codes = [
            None
            if rng.random() < 0.08
            else rng.randrange(k)
            if rng.random() < noise[s] / 1e6
            else y[z]
            for s, z in zip(sources, truth, strict=True)
        ]
        fields.append(Field(k, codes, noise))
    prior = PartitionSpec("mep-v1", lambda_ppm=250000, discount_ppm=500000)
    return Study("known", sources, fields, prior, (1 - d) / (theta + 1), truth)


def studies(panel: str) -> Study:
    """Use held-out entities and two fresh synthetic seeds."""
    train: Population
    test: Population
    match panel:
        case "known":
            return known()
        case "sn":
            train, test = procurement(development=True), procurement()
        case "restaurant":
            train, test = restaurant(development=True), restaurant()
        case "pairs":
            train, test = synthetic_holdout(seed=129893), synthetic_holdout(seed=314857)
        case "triples":
            train, test = synthetic(seed=21419), synthetic(seed=238471)
        case _:
            raise ValueError("unknown roster")
    n = len(train.rows)
    base = len(train.truth) / math.comb(n, 2)
    fields = []
    for (k, a), (level, b) in zip(columns(train.rows), columns(test.rows), strict=True):
        if k != level:
            raise ValueError("alphabet")
        if any(x is not None for x in a):
            fields.append(Field(k, b, [channel_fit(a, train.truth, k)]))
    spec = models(n, base)["mep"]
    return Study(
        panel,
        [0] * len(test.rows),
        fields,
        spec,
        base,
        reference(len(test.rows), test.truth),
    )


def run_request(study: Study, method: str) -> dict[str, object]:
    return {
        "law": LAW,
        "channels": study.channels,
        "sources": study.sources,
        "selection": study.prior.wire(),
        "budget": BUDGET,
        "method": method,
    }


type Diagnostic = dict[str, float | None]


def diagnose(values: F) -> Diagnostic:
    """Rank and folded split R-hat, bulk and tail ESS, mean MCSE."""
    if (
        values.ndim != 2
        or values.shape[0] < 4
        or values.shape[1] < 64
        or not np.isfinite(values).all()
    ):
        raise ValueError("diagnostic input")
    missing: Diagnostic = {k: None for k in ("rhat", "bulk", "tail", "mcse")}
    if np.ptp(values) == 0:
        return missing
    stats = [
        az.rhat(values, method="rank"),
        az.ess(values, method="bulk"),
        az.ess(values, method="tail"),
        az.mcse(values, method="mean"),
    ]
    return {
        k: float(v) if np.isfinite(v) else None
        for k, v in zip(missing, stats, strict=True)
    }


def passes(d: Diagnostic) -> bool:
    return (
        all(x is not None for x in d.values())
        and (d["rhat"] or math.inf) < 1.01
        and min(d["bulk"] or 0, d["tail"] or 0) >= 400
    )


def diagnostic_report(
    draws: list[list[int]], logs: list[float], p: F, gap: float
) -> tuple[bool, dict[str, object]]:
    """Check all empirical chain ranges and localize the most ambiguous pairs."""
    c = BUDGET["chains"]
    worlds = np.asarray(draws, dtype=np.int32)
    n = worlds.shape[1]
    if worlds.shape != (c * BUDGET["draws"], n):
        raise ValueError("schedule")
    count = [np.bincount(w) for w in worlds]
    scalars = {
        k: diagnose(np.asarray(v, dtype=float).reshape(c, -1))
        for k, v in {
            "entities": [len(a) for a in count],
            "largest": [a.max() for a in count],
            "log_target": logs,
        }.items()
    }
    # A full pair-by-draw cube is unnecessary.
    hits = np.empty((c, len(p)))
    for chain, sub in enumerate(np.split(worlds, c)):
        tally = np.zeros((n, n), dtype=np.int32)
        for w in sub:
            tally += w[:, None] == w[None, :]
        hits[chain] = tally[np.triu_indices(n, 1)] / len(sub)
    ranges = np.ptp(hits, axis=0)
    mean = hits.mean(axis=0)
    order = np.unique(
        np.r_[
            np.argsort(np.abs(p - 0.5), kind="stable")[:12],
            np.argsort(-ranges, kind="stable")[:12],
        ]
    )
    a, b = np.triu_indices(n, 1)
    pairs = []
    for key in order:
        obs = (worlds[:, a[key]] == worlds[:, b[key]]).astype(float).reshape(c, -1)
        diag = diagnose(obs)
        pairs.append(
            {
                "key": int(key),
                "mean": float(mean[key]),
                "conditional": float(p[key]),
                "gap": float(ranges[key]),
                "stats": diag,
            }
        )
    checks = (
        all(map(passes, scalars.values())) and gap <= 0.1 and float(ranges.max()) <= 0.1
    )
    localized = all(
        passes(row["stats"]) and (row["stats"]["mcse"] or math.inf) <= 0.025
        for row in pairs
    )
    return bool(checks and localized), {
        "scalars": scalars,
        "pairs": pairs,
        "raw_max": float(ranges.max()),
        "raw_over": int((ranges > 0.1).sum()),
        "conditional_max": gap,
        "max_estimator_difference": float(np.abs(mean - p).max()),
    }


def fit(case: Study, method: str) -> dict[str, object]:
    payload = json.dumps(run_request(case, method), allow_nan=False)
    start = perf_counter()
    report, ps, pm, as_, am = json.loads(licorne.latent_sample(payload))
    seconds = perf_counter() - start
    worlds = report["worlds"]
    scores = report["log_weights"]
    p = np.asarray(report["probabilities"])
    q = np.asarray(report["complements"])
    allowed, checks = diagnostic_report(worlds, scores, p, report["max_gap"])
    stride = BUDGET["chains"] * BUDGET["draws"] // 256
    result = evaluate(
        case.truth, worlds[::stride], scores[::stride], p, q, case.base, allowed
    )
    return {
        "study": LAW,
        "panel": case.panel,
        "pin": case.pin(),
        "kernel": method,
        "prior": case.prior.wire(),
        "budget": BUDGET,
        "n": len(case.sources),
        "positive": sum(
            case.truth[i] == case.truth[j]
            for i, j in zip(*np.triu_indices(len(case.truth), 1), strict=True)
        ),
        "channels": [(f.levels, f.redraw_ppm) for f in case.fields],
        "seconds": seconds,
        "work": report["work"],
        "bytes": report["bytes"],
        "proposals": [ps, pm],
        "accepted": [as_, am],
        "passes": allowed,
        "diagnostics": checks,
        "stride": stride,
        "metrics": result,
    }


if __name__ == "__main__":
    if sys.argv[2:] == ["long"]:
        BUDGET = {**BUDGET, "draws": 1024, "burn": 256, "seed": 631483}
    elif sys.argv[2:]:
        raise ValueError("unrecognized schedule")
    case = studies(sys.argv[1])
    for method in KERNELS:
        print(
            json.dumps(fit(case, method), sort_keys=True, allow_nan=False), flush=True
        )
