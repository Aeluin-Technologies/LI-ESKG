"""Run the frozen partition diagnostic through the deployed package interfaces."""

import json
import math
import resource
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from hashlib import sha256
from itertools import batched, combinations
from time import perf_counter_ns

from cohorts import diffuse, profile, schedule, words
from li_splink import Field, Record, Reference, Scope
from li_splink.bridge import Plan, Session, Strategy, resolve
from metrics import quality
from retrieval import Population, Row, encode, procurement, synthetic
from retrieval_v2 import FieldSchema, retrieve, synthetic_holdout
from retrieval_v3 import restaurant
from test_bridge import example


def references(source: tuple[Row, ...]) -> tuple[Reference, ...]:
    return tuple(
        Reference(
            i + 1, 1, sha256(json.dumps((r.name, r.code, r.context)).encode()).digest()
        )
        for i, r in enumerate(source)
    )


class Study:
    """Authorized public study only. No materialization or cross-cohort reuse."""

    def __init__(self, source: tuple[Row, ...], panel: str) -> None:
        self.source = source
        roster = references(source)
        base = example()
        model = replace(
            base.model,
            prior=0.01,
            postcode=Field(0.8, 0.05),
            name_frequency_adjustment=True,
            population=panel,
        )
        self.plan = replace(
            base,
            roster=roster,
            scope=Scope(
                sha256(
                    panel.encode() + b"".join(r.content_hash for r in roster)
                ).digest(),
                1,
                1,
            ),
            model=model,
            strategies=(
                Strategy("Document", 21, 1, 1, 1),
                Strategy("Contextual", 31, 1, 1, 1),
            ),
        )

    def records(self, p: Plan) -> tuple[Record, ...]:
        return tuple(
            Record(ref, r.name, r.code)
            for ref, r in zip(p.roster, self.source, strict=True)
        )

    def features(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        return (
            encode(
                (r.name[i : i + 3] for i in range(len(r.name) - 2)) for r in self.source
            ),
            encode(r.context for r in self.source),
        )

    @contextmanager
    def hold(self, p: Plan) -> Iterator[Session]:
        if p != self.plan:
            raise ValueError("population")
        yield Session(
            lambda phase, _: phase != "materialize",
            lambda scope: scope == p.scope,
            lambda *_: False,
            self.features,
        )


def labels(data: Population) -> list[int]:
    """Require complete pair labels before forming reference equivalence classes."""
    group = list(range(len(data.rows)))
    for i, j in sorted(data.truth):
        a, b = group[i], group[j]
        if a != b:
            group = [a if k == b else k for k in group]
    if sum(a == b for a, b in combinations(group, 2)) != len(data.truth):
        raise ValueError("incomplete reference partition")
    return group


def evaluate(data: Population, *, packed: bool = False) -> dict[str, object]:
    """Compare complete panels under one named scheduling and scoring policy."""
    started = perf_counter_ns()
    n = len(data.rows)
    proposed = [-1] * n
    truth = labels(data)
    latency: list[float] = []
    actions: list[tuple[float, bool]] = []
    sq = loss = 0.0
    retained = local = 0
    mixed_loss = mixed_sq = 0.0
    if packed:
        union = retrieve(data.name, data.rows, FieldSchema.NAME)
        groups = schedule(data.rows, union.support)
    else:
        groups = tuple(
            batched(sorted(range(n), key=lambda i: (data.rows[i].name, i)), 6)
        )
    if sorted(i for group in groups for i in group) != list(range(n)):
        raise ValueError("incomplete partition")
    singletons = 0
    for g, ids in enumerate(groups):
        if len(ids) == 1:
            singletons += 1
            proposed[ids[0]] = g * 6
            continue
        source = tuple(data.rows[i] for i in ids)
        study = Study(tuple(map(words, source)) if packed else source, data.name)
        if packed:
            study.plan = profile(study.plan)
        start = perf_counter_ns()
        with closing(sqlite3.connect(":memory:")) as db:
            result = resolve(db, study, study.plan, study.records)
        latency.append((perf_counter_ns() - start) / 1e6)
        if result.decision != "Hypothesis" or len(result.marginals) != math.comb(
            len(ids), 2
        ):
            raise ValueError("missing exact law")
        assignment, mass = result.partitions[0]
        for idx, block in zip(ids, assignment, strict=True):
            proposed[idx] = g * 6 + block
        error = False
        for i, j, p in result.marginals:
            a, b = ids[i], ids[j]
            same = truth[a] == truth[b]
            error |= same != (proposed[a] == proposed[b])
            if not 0 <= p <= 1:
                raise ValueError("invalid marginal")
            local += 1
            retained += int(same)
            sq += (p - same) ** 2
            q = diffuse(n, p)
            mixed_loss -= math.log(q if same else 1 - q)
            mixed_sq += (q - same) ** 2
            correct = p if same else 1 - p
            loss += -math.log(correct) if correct else math.inf
        actions.append((mass, error))
    blocked = len(data.truth) - retained
    possible = math.comb(n, 2)
    outside_negative = possible - local - blocked
    q0 = diffuse(n, 0)
    mixed_loss -= blocked * math.log(q0) + outside_negative * math.log1p(-q0)
    mixed_sq += blocked * (1 - q0) ** 2 + outside_negative * q0**2
    if min(proposed) < 0 or not local:
        raise ValueError("missing evaluation")
    curve = []
    for threshold in (0.0, 0.5, 0.8, 0.95):
        selected = [wrong for mass, wrong in actions if mass >= threshold]
        curve.append(
            (
                threshold,
                len(selected) / len(actions),
                sum(selected) / len(selected) if selected else None,
            )
        )
    latency.sort()
    return {
        "population": data.name,
        "observations": n,
        "cohorts": len(actions),
        "singletons_outside_solver": singletons,
        "schedule": "evidence-v1" if packed else "sorted-six",
        "sensitivity_brier": mixed_sq / possible,
        "sensitivity_logloss": mixed_loss / possible,
        "elapsed_ms": (perf_counter_ns() - started) / 1e6,
        "cohort_pairs": local,
        "all_pairs": possible,
        "outside_positive": blocked,
        "positives": len(data.truth),
        "risk_coverage": curve,
        "brier": (sq + blocked) / possible,
        "logloss": "infinite"
        if blocked or not math.isfinite(loss)
        else loss / possible,
        "local_brier": sq / local,
        "local_logloss": loss / local if math.isfinite(loss) else "infinite",
        "latency_ms": [
            latency[math.ceil(q * len(latency)) - 1] for q in (0.5, 0.95, 0.99)
        ],
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **quality(truth, proposed),
    }


if __name__ == "__main__":
    packed = sys.argv[1:] == ["cohorts"]
    loaders = (
        (synthetic, procurement, restaurant, lambda: synthetic_holdout(seed=295081))
        if packed
        else (synthetic, procurement)
    )
    for load in loaders:
        result = evaluate(load(), packed=packed)
        print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)
