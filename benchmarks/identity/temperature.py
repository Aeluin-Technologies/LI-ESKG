"""Fit composite energy slopes on a disjoint fold. No product defaults."""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from itertools import batched, product

import numpy as np
from exchangeable import support
from li_splink.bridge import resolve
from metrics import potentials, reference
from ordered import panels
from partitions import Study
from retrieval import Population
from stability import B, F, scores


@dataclass(frozen=True)
class Cases:
    """A fixed-size set of exact subproblems and separate evaluation labels."""

    links: F
    blocks: F
    energy: F
    count: F
    truth: B

    def predict(self, *, fixed: bool, slope: float, reward: float) -> dict[str, float]:
        divisor = self.links.shape[1] if fixed else self.count
        logits = slope * self.energy / divisor + reward * self.blocks
        mass = np.exp(logits - logits.max(axis=1, keepdims=True))
        law = mass / mass.sum(axis=1, keepdims=True)
        return scores(
            (law @ self.links).ravel(), self.truth, (law @ (1 - self.links)).ravel()
        )

    def fit(self, fixed: bool) -> tuple[float, float]:
        """Minimize training marginal log loss with an explicit finite grid."""

        def loss(pair: tuple[float, float]) -> float:
            p = self.predict(fixed=fixed, slope=pair[0], reward=pair[1])
            return p["logloss"]

        return min(
            product((0.0, 0.5, 1.0, 2.0, 4.0, 6.0), (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
            key=loss,
        )


def cases(data: Population, n: int) -> Cases:
    worlds = support(n)
    a, b = np.triu_indices(n, 1)
    links = (worlds[:, a] == worlds[:, b]).astype(float)
    blocks = 1 + worlds.max(axis=1)
    groups = []
    count = []
    raw = []
    order = sorted(range(len(data.rows)), key=lambda k: (data.rows[k].name, k))
    for group in batched(order, n):
        if len(group) < n:
            # Only training may have a short tail. Record its size.
            break
        study = Study(tuple(data.rows[k] for k in group), data.name)
        study.plan = replace(study.plan, pool="roster-llr/v2")
        with closing(sqlite3.connect(":memory:")) as db:
            result = resolve(db, study, study.plan, study.records)
        weights = potentials(result.exchange, n)
        energy = np.array([weights.get(key, 0.0) for key in zip(a, b, strict=True)])
        count.append(max(1, len(weights)))
        raw.append(links @ energy * len(a))
        groups.append(group)
    local = np.array(reference(len(data.rows), data.truth))[np.array(groups)]
    return Cases(
        links,
        blocks,
        np.stack(raw),
        np.array(count)[:, None],
        (local[:, a] == local[:, b]).ravel(),
    )


def evaluate(train: Population, test: Population) -> None:
    if len(test.rows) % 6:
        raise ValueError("incomplete holdout")
    calibration = cases(train, 6)
    if not calibration.truth.any():
        raise ValueError("no training positives")
    parameters = {fixed: calibration.fit(fixed) for fixed in (False, True)}
    for size in (6, 3):
        sample = cases(test, size)
        if not sample.truth.any():
            raise ValueError("no test positives")
        for fixed, (slope, reward) in parameters.items():
            raw = sample.predict(fixed=fixed, slope=1.0, reward=0.0)
            fitted = sample.predict(fixed=fixed, slope=slope, reward=reward)
            print(
                json.dumps(
                    {
                        "panel": test.name,
                        "profile": "roster-llr/v2" if fixed else "pooled-llr/v1",
                        "train_tail": len(train.rows) % 6,
                        "training_pairs": len(calibration.truth),
                        "size": size,
                        "pairs": len(sample.truth),
                        "selected_positive": int(sample.truth.sum()),
                        "total_positive": len(test.truth),
                        "slope": slope,
                        "reward": reward,
                        "raw": raw,
                        "fitted": fitted,
                    },
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    for train, test in panels():
        if test.name in {"sn", "restaurant"}:
            evaluate(train, test)
