"""Static public data model with support prepared on an independent entity fold."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from statistics import median_low

from .sources import Population, Row
from .splits import InsufficientFrame, closed_groups


def _feature(row: Row, field: int):
    return (*row.text, row.category, row.numeric, row.temporal)[field]


def _encode(kind, value, vocabulary):
    if value is None:
        return None
    if kind == "Category":
        return {kind: vocabulary.get(value, len(vocabulary))}
    if kind == "Text":
        # The observable here is the declared 256-scalar prefix, including for support.
        return {kind: value[:256]}
    if kind == "Numeric":
        return {kind: (value // 100) * 100}
    return {kind: value}


def design(
    support: tuple[Row, ...], observed: tuple[Row, ...], smoothing: tuple[Row, ...] = ()
) -> tuple[dict, dict]:
    """Two modes or two medians per retained field. Unknown texts retain their surface."""
    schema = []
    options = []
    vocab = {}
    columns = []
    unrepresented = []
    truncation = []
    for field in (0, 1, 3, 4, 2):
        values = [x for r in support if (x := _feature(r, field)) is not None]
        if not values:
            continue
        kind = ("Text", "Text", "Category", "Numeric", "Time")[field]
        if kind == "Category":
            vocab = {v: i for i, (v, _) in enumerate(Counter(values).most_common(63))}
            counts = Counter(
                vocab.get(r.category, len(vocab))
                for r in smoothing
                if r.category is not None
            )
            denom = counts.total() + len(vocab) + 1
            params = {"mass": [(1 + counts[k]) / denom for k in range(len(vocab) + 1)]}
        elif kind == "Text":
            params = {"aliases": []}
        elif kind == "Numeric":
            params = {"origin": 0, "width": 100, "bins": 100000, "decay": 0.05}
        else:
            params = {
                "origin": 1000,
                "width": 1,
                "bins": 2000,
                "decay": 0.5,
                "offset": 0,
            }
        if kind in ("Time", "Numeric"):
            ordered = sorted(values)
            modes = [
                median_low(ordered[: max(1, len(values) // 2)]),
                median_low(ordered[len(values) // 2 :]),
            ]
        else:
            modes = [v for v, _ in Counter(values).most_common(2)]
        choices = []
        for value in modes:
            encoded = _encode(kind, value, vocab)
            if encoded not in choices:
                choices.append(encoded)
        options.append(choices)
        schema.append({"kind": {kind: params}, "mask": {"Mcar": {"absent": 0.1}}})
        truncation.append(
            sum(
                isinstance(x, str) and len(x) > 256
                for row in observed
                if (x := _feature(row, field)) is not None
            )
        )
        column = [_encode(kind, _feature(r, field), vocab) for r in observed]
        unrepresented.append(sum(x is not None and x not in choices for x in column))
        columns.append(column)
        if len(columns) == 3:
            break
    if len(columns) < 2:
        raise ValueError("insufficient training support")
    rows = [
        {
            "source": r.source,
            "time": 0,
            "document": 0,
            "fields": [c[i] for c in columns],
        }
        for i, r in enumerate(observed)
    ]
    states = [
        {"versions": [{"since": 0, "fields": list(v)}]}
        for v in itertools.product(*options)
    ]
    classes = [options[0].index(s["versions"][0]["fields"][0]) for s in states]
    source = {
        "bad": 0.1,
        "stale": 0.0,
        "error": [0.2] * len(schema),
        "absence": [0.1] * len(schema),
    }
    scenario = {
        "weight": 0.5,
        "prior": [1 / len(states)] * len(states),
        "channel_scenario": {"sources": [source, source], "documents": [0.0]},
    }
    return {
        "states": states,
        "classes": classes,
        "observations": {"schema": schema, "rows": rows},
        "scenarios": [scenario.copy(), scenario.copy()],
    }, {
        "unrepresented": unrepresented,
        "prefix_truncated": truncation,
        "fields": [next(iter(s["kind"])) for s in schema],
        "states": len(states),
    }


def fit(train: Population, observed: tuple[Row, ...]) -> tuple[dict, dict]:
    """Fit global scenario weights and state priors on groups disjoint from support."""
    import licorne

    unit = closed_groups(train)
    representative = {}
    for i, k in enumerate(unit):
        representative.setdefault(k, train.records[i])
    support = tuple(v for k, v in representative.items() if k % 4 == 0)
    smoothing = tuple(v for k, v in representative.items() if k % 4 == 2)
    fitting = tuple(r for k, r in zip(unit, train.records, strict=True) if k % 2)
    if not fitting:
        raise InsufficientFrame("insufficient groups")
    prior, _ = design(support, fitting, smoothing)
    target, audit = design(support, observed, smoothing)
    states = [s["versions"][0]["fields"] for s in prior["states"]]
    groups = [k // 2 for k in unit if k % 2]
    # Joint occurrence of the first prototype and the last field's second prototype.
    interaction = [int(h[0] == states[0][0] and h[-1] != states[0][-1]) for h in states]
    request = {
        "projection": prior,
        "groups": groups,
        "features": [interaction],
        "betas": [[0.0], [1.0]],
        "penalty": 1.0,
    }
    result = json.loads(licorne.general_fit(json.dumps(request, allow_nan=False)))
    for scenario, p, w in zip(
        target["scenarios"], result["priors"], result["weights"], strict=True
    ):
        scenario.update(prior=p, weight=w)
    audit.update(
        support_units=len(support),
        smoothing_units=len(smoothing),
        channel="fixed private research noise, no audited redraw indicators",
        fit_units=len(set(groups)),
        weights=result["weights"],
        interaction_nonconstant=len(set(interaction)) > 1,
    )
    return target, audit
