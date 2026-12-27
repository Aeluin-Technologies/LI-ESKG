"""F4 whole-partition scoring. Private computations with independently checked charges."""

import json
import math
from dataclasses import dataclass
from itertools import combinations

import licorne
import numpy as np

from . import fitted_copy as f3

ARMS = ("CC", "JC", "CJ", "JJ")
LOG_HALF = math.log(0.5)


@dataclass(frozen=True, repr=False)
class Mass:
    """An event and its complement with an explicit side for the rare log probability."""

    log_minor: float
    partition_is_minor: bool

    def __post_init__(self):
        if (
            type(self.log_minor) is not float
            or not math.isfinite(self.log_minor)
            or self.log_minor > LOG_HALF
            or type(self.partition_is_minor) is not bool
        ):
            raise ValueError("invalid smaller event")

    def logs(self) -> tuple[float, float]:
        """Only for weighted sums. Count the approximation when constructing the grid."""
        major = 0.0 if self.log_minor < -700 else math.log1p(-math.exp(self.log_minor))
        return (
            (self.log_minor, major)
            if self.partition_is_minor
            else (major, self.log_minor)
        )

    def loss(self, n: int) -> dict:
        if not 2 <= n <= 512:
            raise ValueError("invalid size")
        if not self.partition_is_minor and self.log_minor < -700:
            return {
                "log_only": True,
                "per_row": None,
                "log_per_row": self.log_minor - math.log(n),
            }
        loss = -self.logs()[0] / n
        return {"log_only": False, "per_row": loss, "log_per_row": math.log(loss)}


@dataclass(frozen=True, repr=False)
class Grid:
    """Access restricted to the worker. Events are in the F3 cell order."""

    reports: np.ndarray
    events: np.ndarray
    root: float
    charge: dict
    omitted: int


def _check_envelope(raw: str, tag: str, n: int, m: int, charge: dict) -> dict:
    if len(raw.encode()) > 8192:
        raise ValueError("oversized score")
    out = json.loads(raw)
    expected = charge | {"n": n, "m": m}
    if (
        set(out)
        != set(expected)
        | {"origin", "abstain", "publishable", "strength", "log_root", "grid"}
        or out["origin"] != "private_token_partition_v1"
        or out["strength"] != tag
        or out["abstain"] is not True
        or out["publishable"] is not False
        or type(out["log_root"]) is not float
        or not math.isfinite(out["log_root"])
        or out["log_root"] > 0
        or type(out["grid"]) is not list
        or len(out["grid"]) != 4
        or any(
            type(out[k]) is not int or out[k] != v or v < 1 for k, v in expected.items()
        )
    ):
        raise ValueError("private score mismatch")
    return out


def native(data: dict, labels: list[int], orders: list[list[int]]) -> Grid:
    """One bounded score per strength. Reject any change in frame, origin or charge."""
    n, m, t = len(data["rows"]), len(orders), len(data["training"])
    if (
        set(data) != {"groups", "training", "design", "rows", "work", "bytes"}
        or not 2 <= t <= 512
        or not 2 <= n <= 512
        or not 1 <= m <= 100
        or len(labels) != n
    ):
        raise ValueError("invalid frame")
    s = t + n
    present = [None not in row for row in data["training"]]
    groups = data["groups"]
    frame = data["design"]
    count = [0, 0]
    for i, j in combinations(range(t), 2):
        if (
            present[i]
            and present[j]
            and (frame == "All" or frame["Cross"][i] != frame["Cross"][j])
        ):
            count[groups[i] == groups[j]] += 1
    charge = {
        "work": 16384 * s * s + 65536 * s + 131072 + 256 * m * n * n,
        "bytes": 16384 * s + 16 * n * (n - 1) + 1048576 + 65536 + 64 * m * n,
        "linked": count[1],
        "unlinked": count[0],
    }
    root = None
    reports = []
    events = []
    omitted = 0
    for tag in f3.STRENGTH:
        req = data | {"partition": labels, "orders": orders, "strength": tag}
        out = _check_envelope(
            licorne.general_token_partition_v1(json.dumps(req, allow_nan=False)),
            tag,
            n,
            m,
            charge,
        )
        if root is not None and root != out["log_root"]:
            raise ValueError("changed base")
        root = out["log_root"]
        for cell in out["grid"]:
            if (
                set(cell)
                != {"log_reports", "lambda", "log_minor", "partition_is_minor"}
                or type(cell["lambda"]) is not float
                or (tag, cell["lambda"]) != f3.GRID[len(events)]
                or type(cell["log_reports"]) is not float
                or not math.isfinite(cell["log_reports"])
                or root + cell["log_reports"] >= 1e-10
            ):
                raise ValueError("changed grid")
            mass = Mass(cell["log_minor"], cell["partition_is_minor"])
            reports.append(cell["log_reports"])
            events.append(mass.logs())
            omitted += int(mass.log_minor < -700)
    if root is None or len(events) != 16:
        raise ValueError("incomplete grid")
    return Grid(np.array(reports), np.array(events), root, charge, omitted)


class Audit(f3.Loss):
    """F3 scaled reduction counters, excluding symbolic conversions."""


def score(logs: np.ndarray, events: np.ndarray, audit: Audit) -> Mass:
    """Score only after predictions are fixed. Recenter separately on each event."""
    if (
        logs.ndim != 1
        or events.shape != (len(logs), 2)
        or not np.isfinite(events).all()
        or np.any(events > 0)
        or not np.all(np.abs(np.logaddexp(*events.T)) < 1e-10)
    ):
        raise ValueError("unnormalized partition events")
    _, base = f3.normalize(logs, audit)
    _, a = f3.normalize(logs + events[:, 0], audit)
    _, b = f3.normalize(logs + events[:, 1], audit)
    if not abs(float(np.logaddexp(a, b)) - base) < 1e-10:
        raise ArithmeticError("lost partition mass")
    d = abs(a - b)
    return Mass(-d - math.log1p(math.exp(-d)), a <= b)


@dataclass(frozen=True, repr=False)
class Forecast:
    """Confidential forecasts with full log weights preserved for later scoring."""

    logs: np.ndarray
    weights: np.ndarray
    tails: np.ndarray
    summary: dict


def _forecast(logs: np.ndarray, cells: list[f3.Cell], audit: Audit) -> Forecast:
    weights, _ = f3.normalize(logs, audit)
    tails = np.zeros_like(cells[0].tails)
    for w, cell in zip(weights, cells, strict=True):
        tails += audit.weighted(float(w), cell.tails)
    f3._tails(tails)
    variance = np.zeros_like(tails[0])
    for w, cell in zip(weights, cells, strict=True):
        variance += audit.weighted(float(w), (cell.tails[0] - tails[0]) ** 2)
    if not np.all((variance >= 0) & (variance <= 0.25 + 1e-10)):
        raise ArithmeticError("invalid variance")
    summary = f3._moments(list(range(16)), weights) | {
        "upper_gamma": math.fsum(
            float(w)
            for w, (tag, _) in zip(weights, f3.GRID, strict=True)
            if tag == "double"
        ),
        "tail_means": tails.mean(axis=1).tolist(),
        "max_unit_error": float(abs(tails.sum(axis=0) - 1).max()),
        "mean_variance": float(variance.mean()),
        "max_variance": float(variance.max()),
        "variance_over_cent": int(np.count_nonzero(variance > 0.01)),
    }
    for array in (logs, weights, tails):
        array.setflags(write=False)
    return Forecast(logs, weights, tails, summary)


def predict(
    study: f3.Study, train: Grid, audit: Audit
) -> tuple[dict[str, Forecast], dict]:
    """Evaluate all four designs without access to the prediction partition."""
    original = np.array([cell.train for cell in study.cells])
    reports = np.array([cell.predict for cell in study.cells])
    labelled = train.events[:, 0] + train.reports
    if (
        len(original) != 16
        or train.charge["linked"] != study.audit["training_charge"]["linked"]
        or train.charge["unlinked"] != study.audit["training_charge"]["unlinked"]
    ):
        raise ValueError("different training support")
    error = float(
        max(
            abs(original - labelled).max(),
            abs(train.root + original[5] - study.arms["fixed"].summary["log_labelled"]),
        )
    )
    if not error < 1e-10:
        raise ValueError("training control changed")
    result = {}
    for arm in ARMS:
        base = labelled if arm[0] == "J" else train.events[:, 0]
        logs = base + reports if arm[1] == "J" else base.copy()
        result[arm] = _forecast(logs, study.cells, audit)
    check = study.arms["joint"]
    match = float(
        max(
            abs(check.tails - result["JJ"].tails).max(),
            abs(check.posterior - result["JJ"].weights).max(),
        )
    )
    if not match < 1e-10:
        raise ValueError("prediction control changed")
    tv = {
        a + "_" + b: 0.5 * math.fsum(abs(result[a].weights - result[b].weights))
        for a, b in combinations(ARMS, 2)
    }
    return result, {"training_error": error, "jj_error": match, "tv": tv}


def assess(
    study: f3.Study, forecasts: dict[str, Forecast], test: Grid, n: int, audit: Audit
) -> tuple[dict, float]:
    """Read held-out labels only through the independent native evaluation score."""
    if tuple(forecasts) != ARMS or any(
        v.tails.flags.writeable or v.weights.flags.writeable or v.logs.flags.writeable
        for v in forecasts.values()
    ):
        raise ValueError("incomplete forecast")
    expected = np.array([cell.predict for cell in study.cells])
    error = float(
        max(
            abs(expected - test.reports).max(),
            abs(test.root + expected[5] - study.arms["fixed"].summary["log_evidence"]),
        )
    )
    if not error < 1e-10:
        raise ValueError("prediction evidence changed")
    return {
        k: score(v.logs, test.events, audit).loss(n) for k, v in forecasts.items()
    }, error
