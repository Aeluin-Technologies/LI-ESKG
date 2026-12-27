"""D1 simulator-only experiment. No change to a registered prior or receipt."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from itertools import permutations, product
from time import perf_counter

import numpy as np
from scipy.special import xlogy

from .channel_oracle import Tails, baseline, design, enumerated
from .evaluation import scores
from .scale import usage
from .simulation import Population, generate, projection

N = 1000
TOL = 1e-10
NAMES = ("general_v1", "general_v2", "matched_v1", "matched_v2")


def discrepancy(first, second) -> float:
    """Fail closed on nonfinite results, incomplete support or equality at the limit."""
    error = float(np.max(np.abs(np.asarray(first) - np.asarray(second))))
    if not error < TOL:
        raise ArithmeticError("D1 oracle mismatch")
    return error


@lru_cache(maxsize=70)
def bijections(sources: tuple[int, ...]):
    """Construct all matches from source membership alone."""
    if len(sources) != 8 or sources.count(0) != 4 or sources.count(1) != 4:
        raise ValueError("invalid design")
    left = [i for i, s in enumerate(sources) if s == 0]
    right = [i for i, s in enumerate(sources) if s == 1]
    frame = design(8)
    cross = np.array([sources[i] != sources[j] for i, j in frame.pairs])
    if len(frame.pairs) != 28 or cross.sum() != 16:
        raise ValueError("query frame")
    indices = []
    for ordered in permutations(right):
        indices.append(
            [
                frame.pairs.index(tuple(sorted((i, j))))
                for i, j in zip(left, ordered, strict=True)
            ]
        )
    matrix = np.zeros((24, 28), dtype=bool)
    matrix[np.arange(24)[:, None], np.array(indices)] = True
    # Match the independent construction to the canonical Rust enumeration.
    admitted = (frame.shared.sum(axis=1) == 4) & ~frame.shared[:, ~cross].any(axis=1)
    # Within-source exclusions imply each block has size at most two.
    lookup = {
        row.tobytes(): int(i) for i, row in enumerate(frame.shared) if admitted[i]
    }
    if len(lookup) != 24 or admitted.sum() != 24 or len(set(map(tuple, indices))) != 24:
        raise ArithmeticError("bijection count")
    worlds = np.array([lookup[row.tobytes()] for row in matrix])
    if len(np.unique(worlds)) != 24:
        raise ArithmeticError("duplicated world")
    return cross, np.asarray(indices), matrix, worlds


def paired_likelihood(pop: Population, dependent: bool) -> np.ndarray:
    """Direct products and sums with ancillary MCAR constants cancelled."""
    states = np.array(list(product(range(4), repeat=3)))
    prior = np.full(64, 1 / 64)
    regimes = [(1.0, 0.05)]
    if pop.scenario == 2 and dependent:
        prior = 0.1 * prior + 0.9 * (states[:, 0] == states[:, 1]) / 16
    if pop.scenario == 6:
        regimes = [(0.7, 0.05), (0.3, 0.525)] if dependent else [(1.0, 0.1925)]
    discrepancy(prior.sum(), 1)
    emissions = np.zeros((8, 64))
    for i, r in enumerate(pop.rows):
        for weight, error in regimes:
            likelihood = np.ones(64)
            for field, value in enumerate(r.fields):
                if value is not None:
                    likelihood *= error / 4 + (1 - error) * (states[:, field] == value)
            emissions[i] += weight * likelihood
    i, j = np.array(design(8).pairs).T
    return (emissions[i] * emissions[j]) @ prior


def normalized(values: np.ndarray) -> np.ndarray:
    if values.shape != (24,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ArithmeticError("invalid restricted mass")
    weights = values / values.sum()
    discrepancy(weights.sum(), 1)
    if np.any(weights <= 0):
        raise ArithmeticError("lost world")
    return weights


def compare(pop: Population) -> tuple[dict[str, Tails], np.ndarray, float]:
    """Cross-check two independent conditionings of a complete exact support."""
    if pop.scenario not in (2, 6) or pop.track != "exact" or pop.split != "design_test":
        raise ValueError("undeclared design")
    frame = design(8)
    cross, indices, matrix, worlds = bijections(tuple(r.source for r in pop.rows))
    i, j = np.asarray(frame.pairs).T
    result = {}
    error = 0.0
    for version in (1, 2):
        law = projection(pop)
        if version == 1:
            law["scenarios"][0]["prior"] = [1 / 64] * 64
            for source in law["scenarios"][0]["channel_scenario"]["sources"]:
                source.update(
                    bad=0.0, error=[0.05 if pop.scenario == 2 else 0.1925] * 3
                )
        unrestricted, masses = enumerated(law, 8)
        if version == 1:
            error = max(error, discrepancy(unrestricted, baseline(pop)))
        weights = normalized(masses[worlds])
        direct = normalized(paired_likelihood(pop, version == 2)[indices].prod(axis=1))
        error = max(error, discrepancy(weights, direct))
        tails = (direct @ matrix, direct @ (~matrix))
        for want, mask in zip(
            tails, (frame.shared[worlds], ~frame.shared[worlds]), strict=True
        ):
            error = max(error, discrepancy(want, weights @ mask))
        p, q = tails
        sums = np.bincount(np.concatenate((i, j)), weights=np.tile(p, 2))
        error = max(error, discrepancy(p + q, 1), discrepancy(sums, 1))
        if np.any(p[~cross] != 0) or np.any(p[cross] <= 0) or np.any(q <= 0):
            raise ArithmeticError("incorrect pair support")
        # Normalize the independently summed tails after verifying them.
        # Structural negatives then have exactly (0,1), even under roundoff.
        total = p + q
        result["general_v" + str(version)] = unrestricted
        result["matched_v" + str(version)] = (p / total, q / total)
    return result, cross, error


def gains(values: np.ndarray, indices: np.ndarray, expected: bool) -> dict:
    """Ratios of means. Bootstrap entire independent rosters in paired draws."""
    contrasts = [("general", 0, 1), ("matched", 2, 3)]
    if expected:
        contrasts.append(("oracle_ceiling_vs_general_v1", 0, 3))
    out = {}
    for name, i, j in contrasts:
        pair = values[:, [i, j]]
        if not np.isfinite(pair).all() or np.any(pair < 0):
            raise ArithmeticError("invalid loss")
        average = pair.mean(axis=0)
        samples = pair[indices].mean(axis=1)
        if np.any(samples[:, 0] <= 0) or average[0] <= 0:
            raise ArithmeticError("invalid denominator")
        gain = 1 - average[1] / average[0]
        out[name] = {
            "gain": float(gain),
            "interval": np.quantile(
                1 - samples[:, 1] / samples[:, 0], [0.025, 0.975]
            ).tolist(),
        }
    return out


def run(scenario: int) -> dict:
    start = perf_counter()
    error = 0.0
    realized = np.empty((N, 4))
    expected = np.empty_like(realized)
    brier = np.empty_like(realized)
    actual = []
    predictions = {key: [] for key in NAMES}
    for rep in range(N):
        pop = generate(scenario, rep, "exact", "design_test")
        results, cross, delta = compare(pop)
        error = max(error, delta)
        t, u = results["matched_v2"]
        truth = np.asarray([pop.gold[i] == pop.gold[j] for i, j in design(8).pairs])
        if truth.sum() != 4 or truth[~cross].any():
            raise ArithmeticError("unexpected simulator design")
        actual.extend(truth[cross])
        entropy = -xlogy(t, t) - xlogy(u, u)
        for column, name in enumerate(NAMES):
            p, q = results[name]
            predictions[name].append((p[cross], q[cross]))
            risks = -xlogy(t, p) - xlogy(u, q)
            if np.any(risks < entropy - TOL):
                raise ArithmeticError("conditional KL violation")
            squared = t * q**2 + u * p**2
            error = max(error, discrepancy(squared - t * u, (p - t) ** 2))
            brier[rep, column] = squared.mean()
            expected[rep, column] = risks.mean()
            realized[rep, column] = -np.log(np.where(truth, p, q)).mean()
    rng = np.random.default_rng([20261229, scenario])
    bootstrap = rng.integers(N, size=(2000, N))
    return {
        "scenario": scenario,
        "protocol": "D1",
        "split": "design_test",
        "replicates": N,
        "resamples": len(bootstrap),
        "pairs_per_roster": 28,
        "cross_per_roster": 16,
        "worlds": 4140,
        "bijections": 24,
        "max_error": error,
        "expected_brier_all_pairs": dict(
            zip(NAMES, brier.mean(axis=0).tolist(), strict=True)
        ),
        "cross_source": {
            key: scores(actual, *np.concatenate(values, axis=1))
            for key, values in predictions.items()
        },
        "all_pairs": {
            kind: {
                "loss": dict(zip(NAMES, values.mean(axis=0).tolist(), strict=True)),
                "contrasts": gains(values, bootstrap, kind == "expected"),
            }
            for kind, values in (("expected", expected), ("realized", realized))
        },
        "seconds": perf_counter() - start,
        "usage": usage(),
        "abstain": True,
        "eligible": False,
        "publication": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", type=int, choices=[2, 6])
    print(json.dumps(run(parser.parse_args().scenario), allow_nan=False))
