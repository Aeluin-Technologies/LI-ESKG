"""One global Gibbs comparison per complete, authorized evaluation panel.

Fit one joint energy table and one pair rate on a separate development
population. Every model sees the same absolute energies, queries and budget.
The original ordered model and whole-system references are separate studies.
"""

import json
import math
import resource
import sys
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from time import perf_counter_ns

import licorne
import numpy as np
from li_splink.bridge import PartitionSpec
from metrics import reference
from ordered import ABSENT, Bin, Bins, panels
from population_candidates import Graph, extract, report
from population_metrics import evaluate
from retrieval import Pair, Population, procurement, synthetic
from retrieval_v2 import synthetic_holdout
from retrieval_v3 import restaurant
from stability import F

BUDGET = {
    "chains": 4,
    "burn": 64,
    "draws": 64,
    "seed": 123,
    "work": 100_000_000_000,
    "bytes": 536_870_912,
}


def geometric_rate(n: int, ppm: int, poisson: bool) -> float:
    """Integrate over the exact count law in O(n), without world enumeration.

    Conditional on k, positive ordered compositions of n are uniform.
    The number of compositions is C(n-1,k-1). The expected within-block
    ordered pair count is 2n(n-k)/(k+1). For Kolchin include the Poisson
    count mass with mean n. Constants independent of k cancel.
    """
    if n < 2 or not 0 < ppm < 1_000_000:
        raise ValueError("geometric prior")
    p = ppm / 1e6
    k = np.arange(1, n + 1, dtype=float)
    factorial = np.array([math.lgamma(i + 1) for i in range(n + 1)])
    log_mass = k * math.log(p / (1 - p)) - factorial[:-1] - factorial[-2::-1]
    if poisson:
        log_mass += k * math.log(n) - factorial[1:]
    mass = np.exp(log_mass - log_mass.max())
    return float((mass / mass.sum()) @ (2 * (n - k) / ((n - 1) * (k + 1))))


def pair_rate(n: int, spec: PartitionSpec) -> float:
    """Prior probability of a shared block under the frozen benchmark configuration."""
    if spec.success_ppm is not None:
        if spec.rate_ppm not in (None, 1_000_000):
            raise ValueError("Poisson rate")
        return geometric_rate(n, spec.success_ppm, spec.rate_ppm is not None)
    if spec.discount_ppm is None:
        raise ValueError("discount")
    theta = spec.theta_ppm or n * (spec.lambda_ppm or 0)
    return (1_000_000 - spec.discount_ppm) / (theta + 1_000_000)


def match(n: int, rate: float, poisson: bool) -> int:
    """The count law has monotone likelihood ratio in p/(1-p)."""
    lo, hi = 1, 999_999
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if geometric_rate(n, mid, poisson) > rate:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda x: abs(geometric_rate(n, x, poisson) - rate))


def models(n: int, rate: float) -> dict[str, PartitionSpec]:
    """Match the unconditional development pair rate, then freeze all parameters."""
    if not 0 < rate < 0.5 or n < 2:
        raise ValueError("development prevalence")
    theta = round((1 / rate - 1) * 1e6)
    per_row = round((0.5 / rate - 1) * 1e6 / n)
    specs = {
        "dp": PartitionSpec(
            "ep-v1", profile="general_clustering", theta_ppm=theta, discount_ppm=0
        ),
        "py": PartitionSpec(
            "ep-v1",
            profile="general_clustering",
            theta_ppm=n * per_row,
            discount_ppm=500_000,
        ),
        "mep": PartitionSpec("mep-v1", lambda_ppm=per_row, discount_ppm=500_000),
        "esc": PartitionSpec("esc-geometric-v1", success_ppm=match(n, rate, False)),
        "kolchin": PartitionSpec(
            "kolchin-geometric-v1", rate_ppm=1_000_000, success_ppm=match(n, rate, True)
        ),
    }
    if max(abs(pair_rate(n, s) - rate) for s in specs.values()) > 1e-7:
        raise ValueError("unmatched prior prevalence")
    return specs


def calibrate(
    n: int, truth: frozenset[Pair], bins: Bins
) -> tuple[float, dict[Bin, float]]:
    """Use the ordered study's two pseudo-observations at the training rate.

    Unmeasured pairs contribute one level with exact sufficient statistics.
    Remove the prior odds once. Unseen levels contribute zero log energy.
    """
    total = math.comb(n, 2)
    base = len(truth) / total
    if not 0 < base < 1 or ABSENT in bins.values():
        raise ValueError("training support")
    counts = Counter(bins.values())
    hits = Counter(bins[e] for e in truth if e in bins)
    counts[ABSENT] = total - len(bins)
    hits[ABSENT] = len(truth) - hits.total()
    weights = {
        key: math.log(
            (hits[key] + 2 * base)
            / (count - hits[key] + 2 * (1 - base))
            * (1 - base)
            / base
        )
        for key, count in counts.items()
    }
    return base, weights


def split_rhat(chains: F) -> float | None:
    """Classical split R-hat. Mark zero within-chain variance as indeterminate."""
    split = chains.reshape(2 * len(chains), -1)
    within = float(split.var(axis=1, ddof=1).mean())
    if not within:
        return None
    return math.sqrt(
        1 - 1 / split.shape[1] + float(split.mean(axis=1).var(ddof=1)) / within
    )


@dataclass(frozen=True)
class Sample:
    """Empirical equal-weight draws and separate conditional marginal estimates."""

    worlds: list[list[int]]
    log_weights: list[float]
    p: F
    q: F
    diagnostics: dict[str, object]
    passes: bool
    work: int


def energies(
    bins: Bins, weights: dict[Bin, float], capacity: float | None, odds: bool = False
) -> list[tuple[int, int, float]]:
    """Cap total attractive energy at either endpoint, before seeing labels.

    For positive w, w' = w / max(1, sum_i / capacity, sum_j / capacity).
    Thus the sum of attractions incident at i cannot exceed capacity.
    Negative energies and the missing-pair level remain unchanged.
    """
    raw = [(i, j, weights.get(key, 0.0)) for (i, j), key in sorted(bins.items())]
    if capacity is None:
        if odds:
            raise ValueError("missing attraction budget")
        return raw
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError("capacity")

    # In v2 allocate by excess odds rather than log odds. A large number
    # of weak hints should not crowd out a strong, unambiguous comparison.
    def share(w: float) -> float:
        return math.expm1(w) if odds else w

    totals: dict[int, list[float]] = {}
    for i, j, w in raw:
        if w > 0:
            totals.setdefault(i, []).append(share(w))
            totals.setdefault(j, []).append(share(w))
    sums = {i: math.fsum(v) for i, v in totals.items()}
    if not odds:
        return [
            (i, j, w * capacity / max(capacity, sums[i], sums[j]) if w > 0 else w)
            for i, j, w in raw
        ]
    return [
        (i, j, min(w, share(w) * capacity / max(sums[i], sums[j])) if w > 0 else w)
        for i, j, w in raw
    ]


def sample(
    n: int,
    graph: Graph,
    weights: dict[Bin, float],
    spec: PartitionSpec,
    capacity: float | None,
    odds: bool,
    budget: dict[str, int],
) -> Sample:
    """Query the full upper triangle only for evaluation, in row-major order."""
    started = perf_counter_ns()
    request = {
        "n": n,
        "selection": spec.wire(),
        "budget": budget,
        "background": weights[ABSENT],
        "edges": energies(graph.bins, weights, capacity, odds),
        "queries": list(combinations(range(n), 2)),
    }
    data = json.loads(licorne.population_sample(json.dumps(request, allow_nan=False)))
    elapsed_ms = (perf_counter_ns() - started) / 1e6
    draws = data["worlds"]
    log = data["log_weights"]
    p, q = (
        np.array(data[key], dtype=float) for key in ("probabilities", "complements")
    )
    iterations = budget["chains"] * budget["draws"]
    if (
        len(draws) != iterations
        or len(log) != iterations
        or any(len(d) != n for d in draws)
        or p.shape != (math.comb(n, 2),)
        or q.shape != p.shape
        or not np.all((0 < p) & (p <= 1) & (0 < q) & (q <= 1))
        or not np.isfinite(log).all()
        or not 0 <= data["max_gap"] <= 1
        or any(not 0 < data[key] <= budget[key] for key in ("work", "bytes"))
    ):
        raise ValueError("incomplete sample")
    np.testing.assert_allclose(p + q, 1.0, rtol=0, atol=1e-12)
    occupancy = [Counter(draw) for draw in draws]
    counts = np.asarray([len(c) for c in occupancy], dtype=float)
    largest = np.asarray([max(c.values()) for c in occupancy], dtype=float)
    rhat = {
        name: split_rhat(np.asarray(x).reshape(budget["chains"], -1))
        for name, x in (("count", counts), ("max_size", largest), ("log_weight", log))
    }
    passes = data["max_gap"] <= 0.1 and all(
        r is not None and r <= 1.05 for r in rhat.values()
    )
    diagnostics = {
        "n": n,
        "prior_rate": pair_rate(n, spec),
        "graph": graph.pin,
        "pairs": p.size,
        "joint_draws": len(draws),
        "unique": len({tuple(d) for d in draws}),
        "elapsed_ms": elapsed_ms,
        "work": data["work"],
        "bytes": data["bytes"],
        "mean_entities": float(counts.mean()),
        "entities_per_row": float(counts.mean() / n),
        "mean_singletons": sum(sum(v == 1 for v in c.values()) for c in occupancy)
        / iterations,
        "mean_largest": float(largest.mean()),
        "max_size": int(largest.max()),
        "mean_largest_share": float(largest.mean() / n),
        "split_rhat": rhat,
        "max_gap": data["max_gap"],
        "status": "diagnostics_passed" if passes else "unresolved",
    }
    return Sample(draws, log, p, q, diagnostics, passes, data["work"])


def revision(full: Sample, previous: Sample, n: int, size: int) -> dict[str, object]:
    """Compare the same pairs after a full recomputation of a changed roster.

    Differences include changed retrieval, prior, likelihood and sampling error.
    Both n and size are complete questions. Only reporting uses the intersection.
    """
    _left, right = np.triu_indices(n, 1)
    delta = abs(full.p[right < size] - previous.p)
    return {
        **previous.diagnostics,
        "shared_pairs": delta.size,
        "mean_absolute_change": float(delta.mean()),
        "max_absolute_change": float(delta.max()),
    }


def compare(
    train: Population,
    panel: Population,
    *,
    balanced: bool = False,
    odds: bool = False,
    extended: str | None = None,
) -> None:
    """Compare all five laws, using exactly one graph for each distinct roster."""
    if odds and not balanced:
        raise ValueError("odds profile requires an attraction budget")
    development = extract(train.name, train.rows)
    base, weights = calibrate(development.n, train.truth, development.bins)
    # For one isolated observation pair, the v2 cap allows at most
    # nine-to-one posterior odds at the development pair prevalence.
    # This is not a bound on the posterior in a larger population.
    capacity = math.log((9 if odds else 1) * (1 - base) / base) if balanced else None
    if balanced and weights[ABSENT] > 0:
        raise ValueError("positive background outside attraction budget")
    specs = models(development.n, base)
    calibration = sha256(
        json.dumps(
            [
                development.pin,
                sorted(train.truth),
                base,
                sorted(weights.items()),
                capacity,
                odds,
            ],
            allow_nan=False,
        ).encode()
    ).hexdigest()
    n = len(panel.rows)
    before = extract(panel.name, panel.rows[: 3 * n // 4]) if extended is None else None
    graph = extract(panel.name, panel.rows)
    after = extract(panel.name, panel.rows[:-1]) if extended is None else None
    selection = report(graph, panel.truth)
    truth = reference(n, panel.truth)
    if panel.name == "sn" and (n != 504 or len(panel.truth) != 88):
        raise ValueError("Spend Network roster")
    if extended is not None:
        if extended not in specs or panel.name != "sn" or not odds:
            raise ValueError("unregistered chain sensitivity")
        budget = dict(BUDGET, burn=128, draws=1024)
        full = sample(n, graph, weights, specs[extended], capacity, odds, budget)
        # Keep every draw for diagnostics and conditional estimates. The
        # quadratic VI action search uses every sixteenth draw in each chain.
        estimates = evaluate(
            truth,
            full.worlds[::16],
            full.log_weights[::16],
            full.p,
            full.q,
            base,
            full.passes,
        )
        print(
            json.dumps(
                {
                    "study": "endpoint-budget/v2-extended",
                    "panel": panel.name,
                    "model": extended,
                    "selection": specs[extended].wire(),
                    "calibration": calibration,
                    "capacity": capacity,
                    "background": weights[ABSENT],
                    "n": n,
                    "positive": len(panel.truth),
                    "budget": budget,
                    "full": full.diagnostics,
                    "metrics": estimates,
                    "decision_stride": 16,
                    "process_peak_rss_kib": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                },
                sort_keys=True,
                allow_nan=False,
            ),
            flush=True,
        )
        return
    if before is None or after is None:
        raise ValueError("missing revisions")
    workloads: set[tuple[int, ...]] = set()
    for name, spec in specs.items():
        first = sample(before.n, before, weights, spec, capacity, odds, BUDGET)
        full = sample(n, graph, weights, spec, capacity, odds, BUDGET)
        last = sample(after.n, after, weights, spec, capacity, odds, BUDGET)
        workloads.add(tuple(run.work for run in (first, full, last)))
        if len(workloads) != 1:
            raise ValueError("unmatched global solve budgets")
        estimates = evaluate(
            truth, full.worlds, full.log_weights, full.p, full.q, base, full.passes
        )
        result = {
            "study": "endpoint-budget/v2"
            if odds
            else "endpoint-budget/v1"
            if balanced
            else "full-population/v1",
            "capacity": capacity,
            "panel": panel.name,
            "model": name,
            "selection": spec.wire(),
            "budget": BUDGET,
            "training": train.name,
            "training_n": development.n,
            "training_positive": len(train.truth),
            "training_base": base,
            "training_prior_rate": pair_rate(development.n, spec),
            "calibration": calibration,
            "background": weights[ABSENT],
            "n": n,
            "positive": len(panel.truth),
            "entities": len(set(truth)),
            "largest_entity": max(Counter(truth).values()),
            "candidates": selection,
            "full": full.diagnostics,
            "metrics": estimates,
            "before_append": revision(full, first, n, before.n),
            "after_removal": revision(full, last, n, after.n),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--extended"]:
        compare(
            procurement(development=True),
            procurement(),
            balanced=True,
            odds=True,
            extended=sys.argv[2],
        )
        sys.exit(0)
    if sys.argv[1:2] in (["--balanced"], ["--odds"]):
        odds = sys.argv[1] == "--odds"
        name = sys.argv[2]
        if name == "sn":
            compare(
                procurement(development=True), procurement(), balanced=True, odds=odds
            )
        elif name == "restaurant":
            compare(
                restaurant(development=True), restaurant(), balanced=True, odds=odds
            )
        elif name == "triples":
            compare(synthetic(seed=21419), synthetic(), balanced=True, odds=odds)
        elif name in {"pairs", "fresh"}:
            compare(
                synthetic_holdout(seed=129893),
                synthetic_holdout(
                    seed=513073 if name == "pairs" else (930173 if odds else 812039)
                ),
                balanced=True,
                odds=odds,
            )
        else:
            raise ValueError("unregistered panel")
        sys.exit(0)
    seen: set[str] = set()
    for training, test in panels():
        if len(sys.argv) == 1 or sys.argv[1:] == [test.name]:
            if test.name in seen:
                raise ValueError("duplicate panel")
            compare(training, test)
            seen.add(test.name)
    if (
        not seen
        or len(sys.argv) == 1
        and seen != {"sn", "restaurant", "synthetic", "synthetic-513073"}
    ):
        raise ValueError("missing panel")
