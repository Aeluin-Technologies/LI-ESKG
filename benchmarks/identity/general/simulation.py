"""Frozen M1 synthetic populations. Only the evaluator sees Population.truth.

The generation order is entity, occurrence, field. All measurements are
drawn before masking. Projection construction sees the design and reports
only, including when a known-channel law deliberately omits support.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import fsum
from random import Random
from statistics import fmean
from typing import TypedDict

from .channel_audit import Posterior, Recovery, contrast, pool, summary


@dataclass(frozen=True)
class Row:
    """Opaque within-run key with measured fields only."""

    key: str
    source: int
    time: int
    fields: tuple[int | None, ...]


@dataclass(frozen=True)
class Truth:
    """Evaluator-only latent path, including censored measurements."""

    initial: tuple[int, ...]
    current: tuple[int, ...]
    bad: bool
    stale: bool
    redraw: tuple[bool, ...]
    measured: tuple[int, ...]
    absent: tuple[bool, ...]


@dataclass(frozen=True)
class Population:
    """Shuffled independent entity sample, with aligned evaluator sidecars."""

    scenario: int
    replicate: int
    track: str
    split: str
    rows: tuple[Row, ...]
    gold: tuple[int, ...]
    truth: tuple[Truth, ...]


def _random(
    scenario: int, replicate: int, track: str, split: str, purpose: str
) -> Random:
    seed = f"20261227/li-v2/{scenario}/{replicate}/{track}/{split}/{purpose}"
    return Random(int.from_bytes(sha256(seed.encode("utf-8")).digest(), "big"))


def _sizes(scenario: int, track: str) -> tuple[int, ...]:
    if track == "exact":
        return {15: (4, 2, 1, 1), 16: (2, 2, 1, 1)}.get(scenario, (2,) * 4)
    if scenario == 15:
        return (16,) * 16 + (2,) * 64 + (1,) * 176
    if scenario == 16:
        return (2,) * 128 + (1,) * 128
    return (2,) * 256


_TAIL = tuple(1.0 / (i * i) for i in range(1, 65))
_SKEW = (0.94, 0.03, 0.02, 0.01)
_STATES = tuple(product(range(4), repeat=3))


def _initial(scenario: int, rng: Random) -> tuple[int, ...]:
    if scenario in (3, 4):
        weights = _TAIL if scenario == 4 else _SKEW
        first = rng.choices(range(len(weights)), weights, k=1)[0]
    else:
        first = rng.randrange(4)
    second = first if scenario == 2 and rng.random() < 0.90 else rng.randrange(4)
    if scenario == 12 and rng.random() < 0.90:
        first = second = 0
    return first, second, rng.randrange(4)


def _observe(
    scenario: int, initial: tuple[int, ...], source: int, time: int, rng: Random
) -> tuple[Truth, tuple[int | None, ...]]:
    current = (initial[0], (initial[1] + 1) % 4, initial[2]) if time else initial
    stale = bool(time and rng.random() < 0.2)
    bad = scenario == 6 and rng.random() < 0.30
    rate = {5: 0.1925, 6: 0.525 if bad else 0.05, 7: (0.01, 0.35)[source]}.get(
        scenario, 0.05
    )
    values = initial if stale else current
    redraw = []
    measured = []
    absent = []
    fields: list[int | None] = []
    for j, value in enumerate(values):
        redraw.append(rng.random() < rate)
        levels = 64 if j == 0 and scenario == 4 else 4
        measured.append(rng.randrange(levels) if redraw[-1] else value)
        m = 0.4 if scenario == 8 else 0.05
        if j == 0 and scenario == 13:
            m = 0.90
        if j == 1 and scenario == 9:
            m = 0.8 if fields[0] == 0 else 0.1
        if j == 1 and scenario == 10:
            m = 0.8 if value == 0 else 0.1
        absent.append(rng.random() < m)
        fields.append(None if absent[-1] else measured[-1])
    return Truth(
        initial, current, bad, stale, tuple(redraw), tuple(measured), tuple(absent)
    ), tuple(fields)


def generate(
    scenario: int, replicate: int, track: str = "exact", split: str = "test"
) -> Population:
    """Draw one M1 replicate. Transfer cohorts are independent extra splits."""
    diagnostic = split == "design_test"
    rescue = split in ("rescue_train", "rescue_test")
    if (
        type(scenario) is not int
        or type(replicate) is not int
        or not 1 <= scenario <= 16
        or not 0 <= replicate < (1000 if diagnostic else 100)
        or (diagnostic and (scenario not in (2, 6) or track != "exact"))
        or (rescue and track != "panel")
    ):
        raise ValueError("unregistered synthetic replicate")
    transfers = ("transfer_train", "transfer_test")
    if track not in ("exact", "panel") or split not in (
        "train",
        "validation",
        "test",
        *transfers,
        "design_test",
        "rescue_train",
        "rescue_test",
    ):
        raise ValueError("unregistered synthetic design")
    if split in transfers and scenario not in (7, 11):
        raise ValueError("unsupported transfer")
    truth_rng, measure_rng, order_rng = (
        _random(scenario, replicate, track, split, p)
        for p in ("truth", "measure", "order")
    )
    sizes = _sizes(scenario, track)
    initial = tuple(_initial(scenario, truth_rng) for _ in sizes)
    records = []
    for group, size in enumerate(sizes):
        for occurrence in range(size):
            source = group % 2 if scenario == 14 else occurrence % 2
            time = occurrence if scenario == 11 else 0
            if split in transfers:
                if scenario == 7:
                    source = int(split == "transfer_test")
                else:
                    time = int(split == "transfer_test")
            truth, observed = _observe(
                scenario, initial[group], source, time, measure_rng
            )
            records.append((group, source, time, truth, observed))
    order_rng.shuffle(records)
    rows = tuple(
        Row(f"r{i}", s, t, fields) for i, (_, s, t, _, fields) in enumerate(records)
    )
    return Population(
        scenario,
        replicate,
        track,
        split,
        rows,
        tuple(x[0] for x in records),
        tuple(x[3] for x in records),
    )


def _mass(scenario: int, x: int, y: int, z: int) -> float:
    """Analytic probability, conditioned on retained support in control 4."""
    if scenario == 2:
        return (0.9 * int(x == y) + 0.1 / 4) / 16
    if scenario == 3:
        return _SKEW[x] / 16
    if scenario == 4:
        return _TAIL[x] / (16 * fsum(_TAIL[:4]))
    if scenario == 12:
        return 0.90 * int(x == y == 0) / 4 + 0.10 / 64
    return 1 / 64


class _Regime(TypedDict):
    prior: list[float]
    weight: float
    channel_scenario: dict[str, object]


class Projection(TypedDict):
    """Strict adapter input, with no evaluation metadata."""

    states: list[dict[str, object]]
    classes: list[int]
    scenarios: list[_Regime]
    observations: dict[str, object]


def _schema(k: int, j: int, mnar: float | None) -> dict[str, object]:
    levels = 64 if k == 4 and j == 0 else 4
    m = 0.4 if k == 8 else (0.90 if k == 13 and j == 0 else 0.05)
    mask: dict[str, object] = {"Mcar": {"absent": m}}
    if k == 9 and j == 1:
        mask = {"Mar": {"driver": 0, "equals": {"Category": 0}, "absent": 0.8}}
    if k == 10 and j == 1:
        mask = {
            "Mnar": {"equals": {"Category": 0}, "absent": 0.8 if mnar is None else mnar}
        }
    return {"kind": {"Category": {"mass": [1 / levels] * levels}}, "mask": mask}


def _version(t: int, values: tuple[int, ...]) -> dict[str, object]:
    return {"since": t, "fields": [{"Category": v} for v in values]}


def projection(pop: Population, *, mnar: float | None = None) -> Projection:
    """Build the sole known-channel law. Support in control 4 is truncated.

    The sensitivity parameter sets absence at latent level zero for control
    10. For every other level absence remains .1, so .1 removes the effect.
    """
    k = pop.scenario
    if mnar is not None and (k != 10 or not 0 < mnar < 1):
        raise ValueError("unsupported sensitivity setting")
    states: list[dict[str, object]] = []
    for x, y, z in _STATES:
        versions = [_version(0, (x, y, z))]
        if k == 11:
            versions.append(_version(1, (x, (y + 1) % 4, z)))
        states.append({"versions": versions})
    sources = []
    for s in (0, 1):
        e = {5: 0.1925, 7: (0.01, 0.35)[s]}.get(k, 0.05)
        sources.append(
            {
                "bad": 0.30 if k == 6 else 0.0,
                "stale": 0.20 if k == 11 else 0.0,
                "error": [e] * 3,
                "absence": [0.05, 0.10 if k in (9, 10) else 0.05, 0.05],
            }
        )
    rows = [
        {
            "source": r.source,
            "document": 0,
            "time": r.time,
            "fields": [None if x is None else {"Category": x} for x in r.fields],
        }
        for r in pop.rows
    ]
    return {
        "states": states,
        "classes": [x for x, _, _ in _STATES],
        "scenarios": [
            {
                "prior": [_mass(k, *h) for h in _STATES],
                "weight": 1.0,
                "channel_scenario": {"sources": sources, "documents": [0.0]},
            }
        ],
        "observations": {
            "schema": [_schema(k, j, mnar) for j in range(3)],
            "rows": rows,
        },
    }


class _Field(TypedDict):
    levels: int
    redraw_ppm: list[int]
    values: list[int | None]


class Baseline(TypedDict):
    """Conditional v1 evidence design."""

    sources: list[int]
    fields: list[_Field]


def v1(pop: Population) -> Baseline:
    """Match the marginal redraw *branch* for every registered source."""
    k = pop.scenario
    ppm = [10000, 350000] if k == 7 else ([192500] * 2 if k in (5, 6) else [50000] * 2)
    return {
        "sources": [r.source for r in pop.rows],
        "fields": [
            {
                "levels": 64 if j == 0 and k == 4 else 4,
                "redraw_ppm": list(ppm),
                "values": [r.fields[j] for r in pop.rows],
            }
            for j in range(3)
        ],
    }


def _truth_cells(rng: Random, n: int) -> tuple[tuple[int, int], ...]:
    return tuple((x, y) for x, y, _ in (_initial(2, rng) for _ in range(n)))


def _predictive(pop: Population, equality: float) -> dict[str, float]:
    """Compare latent and observed frequencies to integrated predictions."""
    # The posterior predictive is affine in the equality probability.
    latent = {
        (x, y): equality / 4 if x == y else (1 - equality) / 12
        for x, y in product(range(4), repeat=2)
    }

    def kernel(x: int | None, y: int) -> float:
        if x is None:
            return 0.05
        return 0.95 * (0.05 / 4 + 0.95 * int(x == y))

    alphabet = (None, 0, 1, 2, 3)
    observed = {
        (x, y): fsum(v * kernel(x, a) * kernel(y, b) for (a, b), v in latent.items())
        for x, y in product(alphabet, repeat=2)
    }
    labels = {
        group: item.initial for group, item in zip(pop.gold, pop.truth, strict=True)
    }
    latent_cells = Counter((x, y) for x, y, _ in labels.values())
    observed_cells = Counter((r.fields[0], r.fields[1]) for r in pop.rows)
    single = Counter(r.fields[0] for r in pop.rows)
    return {
        "latent_joint_tv": 0.5
        * fsum(abs(latent_cells[k] / len(labels) - p) for k, p in latent.items()),
        "observed_joint_tv": 0.5
        * fsum(abs(observed_cells[k] / len(pop.rows) - p) for k, p in observed.items()),
        "observed_first_tv": 0.5
        * fsum(
            abs(single[x] / len(pop.rows) - fsum(observed[x, y] for y in alphabet))
            for x in alphabet
        ),
    }


def recovery() -> Recovery:
    """M4 controls on distinct audited units, outside the M1 roster.

    Scenario 7 indexes a separate source audit stream with the M4 rates
    (.05,.20). M1 source-shift reports are never counted as audit events.
    The second audit is on independent scenario-2 entities. Validation
    samples are freshly generated, without any update to either posterior.
    """
    sources: tuple[list[Posterior], list[Posterior]] = ([], [])
    dependence: list[Posterior] = []
    checks: defaultdict[str, list[float]] = defaultdict(list)
    sensitivity: defaultdict[str, list[float]] = defaultdict(list)
    for rep in range(100):
        audit = _random(7, rep, "panel", "train", "audit")
        holdout = _random(7, rep, "panel", "validation", "audit")
        counts = tuple(
            (sum(audit.random() < p for _ in range(400)), 400) for p in (0.05, 0.2)
        )
        fixed = pool(counts, (0.125,))
        uncertain = pool(counts, (0.05, 0.125, 0.20))
        for index, (p, law, mean) in enumerate(
            zip((0.05, 0.2), fixed.components[0], uncertain.means(), strict=True)
        ):
            sources[index].append(law)
            validation = sum(holdout.random() < p for _ in range(400)) / 400
            checks[f"source_{index}_absolute_error"].append(abs(validation - law.mean))
            sensitivity[f"source_{index}_uncertain_mean"].append(mean)
            sensitivity[f"source_{index}_absolute_shift"].append(abs(mean - law.mean))
        for mean, weight in zip((0.05, 0.125, 0.2), uncertain.weights, strict=True):
            sensitivity[f"posterior_mass_{mean}"].append(weight)
        cells = _truth_cells(_random(2, rep, "panel", "train", "audit"), 400)
        equal = sum(x == y for x, y in cells)
        posterior = Posterior(1 + equal, 401 - equal)
        dependence.append(posterior)
        validation_panel = generate(2, rep, "panel", "validation")
        for key, value in _predictive(validation_panel, posterior.mean).items():
            checks[key].append(value)
    contrasts = {
        "source_0": contrast(0.05, sources[0]),
        "source_1": contrast(0.2, sources[1]),
        "equality": contrast(0.925, dependence),
    }
    limitations: dict[str, object] = {
        "uncertain_hypermean": {k: fmean(v) for k, v in sensitivity.items()},
        "omitted_truth_mass_control_4": fsum(_TAIL[4:]) / fsum(_TAIL),
        "off_grid": {
            "truth": 0.125,
            "support": [0.05, 0.2],
            "nearest_distance": 0.075,
            "identifiable_on_grid": False,
        },
        "aliasing": aliasing(),
        "matched_singletons": missingness(),
        "mechanism": {
            "constant_redraw": 0.1925,
            "shared_redraw": 0.7 * 0.05 + 0.3 * 0.525,
            "constant_joint": 0.1925**2,
            "shared_joint": 0.7 * 0.05**2 + 0.3 * 0.525**2,
        },
        "mnar": {
            "level_zero_absence": [0.02, 0.1, 0.8],
            "identified_from_observed_masks": False,
        },
    }
    return summary(contrasts, {k: fmean(v) for k, v in checks.items()}, limitations)


def aliasing() -> dict[str, list]:
    """Two symmetric binary pair laws matching on every observed cell.

    Under model A, noisy bits follow a uniform entity truth. Under B, both
    bits depend on an external uniform document state only. The agreement
    rates fix all four observed cells by symmetry, even with prior match .5.
    The same observation triggers different asymmetric Binder advice.
    """
    entity_error = (1 - 0.8**0.5) / 2
    document_error = (1 - 0.4**0.5) / 2

    def agree(error: float) -> float:
        return (1 - error) ** 2 + error**2

    same = (agree(entity_error), agree(document_error))
    apart = (0.5, agree(document_error))
    agreement = [0.5 * (s + d) for s, d in zip(same, apart, strict=True)]
    posterior = [0.5 * s / a for s, a in zip(same, agreement, strict=True)]
    return {
        "agreement": agreement,
        "posterior_given_agreement": posterior,
        "binder_merge_3_to_2": [3 * (1 - p) < 2 * p for p in posterior],
    }


def missingness() -> list[dict]:
    """Equivalent singleton masks and report laws, different pair predictions.

    Both mechanisms put .25 mass on each revealed binary truth and .5 on
    absence. With one blank and one observed zero, use independent reporting
    conditional on an entity state. The prior match probability is .5.
    """
    results = []
    for p in (0.3, 0.7):
        latent = (p, 1 - p)
        missing = tuple(1 - 0.25 / m for m in latent)
        blank = fsum(m * r for m, r in zip(latent, missing, strict=True))
        zero = tuple(
            (1 - r) * likelihood
            for r, likelihood in zip(missing, (0.975, 0.025), strict=True)
        )
        revealed = fsum(m * q for m, q in zip(latent, zero, strict=True))
        joint = fsum(m * r * q for m, r, q in zip(latent, missing, zero, strict=True))
        match = joint / (joint + blank * revealed)
        results.append(
            {
                "latent_zero": p,
                "absence": list(missing),
                "observed": [blank, revealed, 1 - blank - revealed],
                "posterior_given_blank_and_zero": match,
                "unit_cost_merge": match > 0.5,
            }
        )
    return results
