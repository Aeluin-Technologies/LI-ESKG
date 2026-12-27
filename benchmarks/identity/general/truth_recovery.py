"""T3 prior-predictive calibration of verified stage counts only."""

from __future__ import annotations

import json
import math
import resource
import sys
import warnings
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import licorne
import numpy as np
from scipy.special import betainc, betaincc, betaln, logsumexp

SEED = 20270111
REPETITIONS = 1000
SIZES = (64, 160, 400)
MASS = (0.60, 0.40)
STAGES = ("sensitivity", "specificity", "omission", "introduction")
SHAPES = (((18, 4), (22, 3), (2, 18), (2, 24)), ((14, 6), (17, 5), (3, 15), (3, 17)))
FIELDS = ("members", "detected", "omitted", "nonmembers", "rejected", "introduced")
MAX_BYTES = 16 << 10
TOL = 1e-10
type Table = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Case:
    """Only counts may cross the calibration boundary."""

    state: int
    truth: tuple[tuple[float, ...], ...]
    counts: Table


@dataclass(frozen=True)
class Fit:
    weights: tuple[float, ...]
    means: tuple[float, ...]
    variances: tuple[float, ...]
    statuses: dict[str, int]


@dataclass(frozen=True)
class Check:
    eligible: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    errors: dict[str, float]
    trials: int


def simulate(r: int) -> Case:
    """One fresh group, with nested downstream opportunities."""
    if type(r) is not int or not 0 <= r < REPETITIONS:
        raise ValueError("unregistered repetition")

    def stream(purpose: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([SEED, 3, r, purpose]))

    state = int(stream(0).random() >= MASS[0])
    truth = []
    tables = []
    for s, k in enumerate(SIZES):
        rates = stream(1 + s)
        probabilities = tuple(float(rates.beta(a, b)) for a, b in SHAPES[state])
        if not all(0 < x < 1 for x in probabilities):
            raise ArithmeticError("invalid simulated truth")
        truth.append(probabilities)
        trials = stream(4 + s)
        d = int(trials.binomial(k, probabilities[0]))
        rejected = int(trials.binomial(k, probabilities[1]))
        omitted = int(trials.binomial(d, probabilities[2]))
        introduced = int(trials.binomial(rejected, probabilities[3]))
        tables.append((k, d, omitted, k, rejected, introduced))
    return Case(state, tuple(truth), tuple(tables))


def request(counts: Table) -> str:
    """Closed synthetic group, no caller-selected prior or inferred truth."""
    if len(counts) != len(SIZES):
        raise ValueError("invalid audit group")
    group = []
    trials = 0
    for s, row in enumerate((*counts, (0,) * 6, ())):
        evidence = {"kind": "reports_only"}
        if s < 4:
            if len(row) != 6 or any(type(x) is not int for x in row):
                raise ValueError("invalid counts")
            m, d, o, u, r, i = row
            if not (m == u == (*SIZES, 0)[s] and 0 <= o <= d <= m and 0 <= i <= r <= u):
                raise ValueError("invalid trial nesting")
            trials += m + u + d + r
            evidence = {"kind": "audited", **dict(zip(FIELDS, row, strict=True))}
        group.append(
            {
                "source": s,
                "field": 0,
                "epoch": 0,
                "degraded": False,
                "evidence": evidence,
            }
        )
    if trials > 2496:
        raise ValueError("trial budget")
    prior = [
        {"weight": w, "stages": [{"alpha": a, "beta": b} for a, b in stages]}
        for w, stages in zip(MASS, SHAPES, strict=True)
    ]
    text = json.dumps(
        {"prior": prior, "group": group}, allow_nan=False, separators=(",", ":")
    )
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError("audit input budget")
    return text


def _unique(items: list[tuple]) -> dict:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _probability(x: object) -> bool:
    return type(x) in (float, int) and 0 < x < 1


def decode(raw: str, counts: Table) -> Fit:
    """Reconcile every returned stage, including both negative controls."""
    if (
        type(raw) is not str
        or len(raw) > MAX_BYTES
        or len(raw.encode("utf-8")) > MAX_BYTES
    ):
        raise ValueError("audit result budget")
    out = json.loads(raw, object_pairs_hook=_unique)
    if (
        type(out) is not dict
        or set(out) != {"weights", "strata", "origin", "abstain", "publishable"}
        or out["origin"] != "stage_audit_v1"
        or out["abstain"] is not True
        or out["publishable"] is not False
    ):
        raise ValueError("invalid research response")
    weights = out["weights"]
    strata = out["strata"]
    if (
        type(weights) is not list
        or len(weights) != 2
        or not all(type(w) in (float, int) and 0 < w <= 1 for w in weights)
        or abs(math.fsum(weights) - 1) >= TOL
        or type(strata) is not list
        or len(strata) != 5
    ):
        raise ValueError("invalid calibration shape")
    statuses = Counter()
    means = []
    variances = []
    for s, entries in enumerate(strata):
        if type(entries) is not list or len(entries) != 4:
            raise ValueError("invalid stages")
        trials = (0,) * 4
        if s < 3:
            m, d, _, u, r, _ = counts[s]
            trials = (m, u, d, r)
        for n, value in zip(trials, entries, strict=True):
            status = "unidentified" if s == 4 else "audited" if n > 0 else "no_trials"
            statuses[status] += 1
            if status != "audited":
                if value != {"status": status}:
                    raise ValueError("unsupported stage estimate")
                continue
            if (
                type(value) is not dict
                or set(value) != {"status", "trials", "mean", "variance"}
                or value["status"] != status
                or type(value["trials"]) is not int
                or value["trials"] != n
                or not _probability(value["mean"])
                or not _probability(value["variance"])
                or value["variance"] >= value["mean"] * (1 - value["mean"])
            ):
                raise ValueError("invalid audited estimate")
            means.append(value["mean"])
            variances.append(value["variance"])
    return Fit(tuple(weights), tuple(means), tuple(variances), dict(statuses))


def _tail(
    a: np.ndarray, b: np.ndarray, w: np.ndarray, x: np.ndarray, upper: bool
) -> np.ndarray:
    function = betaincc if upper else betainc
    return (w * function(a, b, x[:, None])).sum(axis=1)


def endpoint(a: np.ndarray, b: np.ndarray, w: np.ndarray, upper: bool) -> np.ndarray:
    """Direct equal-tail mixture inversion, with no complementary subtraction."""
    low = np.zeros(len(a))
    high = np.ones(len(a))
    for _ in range(60):
        x = (low + high) * 0.5
        p = _tail(a, b, w, x, upper)
        if not np.all(np.isfinite(p)):
            raise ArithmeticError("invalid CDF")
        move = p > 0.025 if upper else p < 0.025
        low = np.where(move, x, low)
        high = np.where(move, high, x)
    return (low + high) * 0.5


def verify(tables: list[Table], fits: list[Fit]) -> Check:
    """Independent log-beta reference and second raw moments, folded once per group."""
    if not 1 <= len(fits) == len(tables) <= REPETITIONS:
        raise ValueError("incomplete audit batch")
    values = np.asarray(tables, dtype=np.int64)
    if values.shape != (len(fits), 3, 6):
        raise ValueError("inconsistent audit design")
    successes = values[:, :, [1, 4, 2, 5]]
    trials = values[:, :, [0, 3, 1, 4]]
    if np.any(trials.sum(axis=(1, 2)) > 2496):
        raise ValueError("excessive audit effort")
    # Axes are repetition, source, stage and shared hyperstate.
    alpha, beta = np.asarray(SHAPES, dtype=float).transpose(2, 1, 0)
    a = alpha + successes[..., None]
    b = beta + (trials - successes)[..., None]
    logs = np.log(MASS) + (betaln(a, b) - betaln(alpha, beta)).sum(axis=(1, 2))
    reference = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))
    reported = np.asarray([fit.weights for fit in fits])
    if not np.all(reference > 0):
        raise ArithmeticError("unsupported hyperstate weights")
    eligible = trials > 0
    a, b = a[eligible], b[eligible]
    if not 1 <= len(a) <= 12000:
        raise ArithmeticError("interval budget")
    indices = np.nonzero(eligible)[0]
    w = reference[indices]
    total = a + b
    first = (w * a / total).sum(axis=1)
    second = (w * a * (a + 1) / (total * (total + 1))).sum(axis=1)
    means = np.concatenate([fit.means for fit in fits])
    variances = np.concatenate([fit.variances for fit in fits])
    if means.shape != first.shape or variances.shape != first.shape:
        raise ArithmeticError("incomplete moments")
    lower = endpoint(a, b, reported[indices], False)
    upper = endpoint(a, b, reported[indices], True)
    if not np.all((0 < lower) & (lower < upper) & (upper < 1)):
        raise ArithmeticError("unsupported interval")

    def maximum(x: np.ndarray) -> float:
        return float(np.max(np.abs(x)))

    errors = {
        "normalization": maximum(reported.sum(axis=1) - 1),
        "reference_normalization": maximum(reference.sum(axis=1) - 1),
        "weights": maximum(reference - reported),
        "mean": maximum(first - means),
        "variance": maximum(second - first**2 - variances),
        "lower_tail": maximum(_tail(a, b, w, lower, False) - 0.025),
        "upper_tail": maximum(_tail(a, b, w, upper, True) - 0.025),
    }
    if not all(error < TOL for error in errors.values()):
        raise ArithmeticError("analytic calibration mismatch")
    return Check(eligible, means, variances, lower, upper, errors, int(trials.sum()))


def standardized(bias: float, series: np.ndarray) -> float | None:
    if len(series) < 2 or np.ptp(series) == 0:
        return None
    scale = float(series.std(ddof=1))
    return abs(bias) / scale if scale > 0 and math.isfinite(scale) else None


def _summary(truth: np.ndarray, check: Check, keep: np.ndarray) -> dict:
    count = int(keep.sum())
    if not count:
        return {
            "eligible_repetitions": 0,
            "coverage_pass": False,
            "bias_m4": None,
            "bias_paired": None,
        }
    m = check.means[keep]
    actual = truth[keep]
    error = m - actual
    bias = float(error.mean())
    lo = check.lower[keep]
    hi = check.upper[keep]
    covered = int(np.count_nonzero((lo <= actual) & (actual <= hi)))
    coverage = covered / count
    variance = float(check.variances[keep].mean())
    mse = float(np.mean(error**2))
    return {
        "eligible_repetitions": count,
        "covered": covered,
        "coverage": coverage,
        "coverage_mcse": math.sqrt(coverage * (1 - coverage) / count),
        "mean_width": float(np.mean(hi - lo)),
        "mean_truth": float(actual.mean()),
        "mean_estimate": float(m.mean()),
        "mean_variance": variance,
        "mse": mse,
        "variance_minus_mse": variance - mse,
        "signed_error": bias,
        "bias_m4": standardized(bias, m),
        "bias_paired": standardized(bias, error),
        "coverage_pass": count >= 990 and 0.90 <= coverage <= 0.98,
    }


def _screen(rows: list[dict]) -> dict:
    if len(rows) != 12:
        raise ArithmeticError("incomplete rate grid")
    summary = {"coverage_pass": all(r["coverage_pass"] for r in rows)}
    for key in ("bias_m4", "bias_paired"):
        scales = [r[key] for r in rows]
        summary["median_" + key] = None if None in scales else float(np.median(scales))
    medians = [summary["median_bias_m4"], summary["median_bias_paired"]]
    if None in medians:
        summary["status"] = "indeterminate"
    elif summary["coverage_pass"] and all(m < 0.15 for m in medians):
        summary["status"] = "passed"
    else:
        summary["status"] = "failed"
    return summary


def recovery() -> dict:
    """Measure all 1,000 fresh groups. No fixture belongs to the measured cohort."""
    start = perf_counter()
    cases = []
    fits = []
    statuses = Counter()
    for r in range(REPETITIONS):
        case = simulate(r)
        raw = licorne.general_truth_calibrate_v1(request(case.counts))
        fit = decode(raw, case.counts)
        cases.append(case)
        fits.append(fit)
        statuses.update(fit.statuses)
    verified = verify([case.counts for case in cases], fits)
    count = int(verified.eligible.sum())
    extra = 12000 - count
    if (
        statuses != {"audited": count, "no_trials": 4000 + extra, "unidentified": 4000}
        or sum(statuses.values()) != 20000
    ):
        raise ArithmeticError("status reconciliation")
    actual = np.asarray([case.truth for case in cases])[verified.eligible]
    _, source, stage = np.nonzero(verified.eligible)
    rates = [
        {
            "source": s,
            "stage": name,
            **_summary(actual, verified, (source == s) & (stage == j)),
        }
        for s in range(3)
        for j, name in enumerate(STAGES)
    ]
    states = np.asarray([case.state for case in cases])
    probabilities = np.asarray([fit.weights[1] for fit in fits])
    elapsed = perf_counter() - start
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if elapsed > 600 or rss_kib > (4 << 20):
        raise RuntimeError("T3 worker budget exceeded")
    return {
        "protocol": "T3",
        "study": "stage_recovery",
        "eligible": False,
        "abstain": True,
        "publication": False,
        "seed": SEED,
        "repetitions": len(fits),
        "opportunities_per_branch": SIZES,
        "status_counts": dict(statuses),
        "extra_no_trials": extra,
        "state_counts": np.bincount(states, minlength=2).tolist(),
        "state_one_mean_mass": float(probabilities.mean()),
        "state_one_mse": float(np.mean((probabilities - states) ** 2)),
        "rates": rates,
        "screen": _screen(rates),
        "max_errors": verified.errors,
        "cost": {
            "stage_trials": verified.trials,
            "state_updates": 2 * verified.trials,
            "intervals": count,
            "inversion_terms": 240 * count,
            "residual_terms": 4 * count,
            "elapsed_seconds": elapsed,
            "linux_peak_rss_kib": rss_kib,
        },
    }


if __name__ == "__main__":
    sys.excepthook = lambda kind, *_: print(
        "private recovery withheld", kind.__name__, file=sys.stderr
    )
    warnings.showwarning = lambda _m, kind, *args, **kwargs: print(
        "private recovery warning", kind.__name__, file=sys.stderr
    )
    payload = json.dumps(recovery(), allow_nan=False, separators=(",", ":"))
    if len(payload.encode("utf-8")) + 1 > 256 << 10:
        raise ValueError("audit summary limit")
    print(payload)
