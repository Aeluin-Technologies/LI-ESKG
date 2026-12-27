"""F3 component designs. Unrestricted populations are never expanded to pairs."""

import random
from collections import defaultdict

from . import splits
from .sources import Population
from .splits import InsufficientFrame, closed_groups


def _subset(p: Population, rows: list[int]) -> Population:
    if len(rows) < 2:
        raise InsufficientFrame("training fold too small")
    index = {j: i for i, j in enumerate(rows)}
    links = frozenset(
        (index[i], index[j]) for i, j in p.annotation if i in index and j in index
    )
    return Population(tuple(p.records[i] for i in rows), links, p.universe, p.pin)


def folds(p: Population) -> tuple[Population, Population]:
    """Assign complete entities once and preserve within-fold observation order."""
    if len(p.records) > 512:
        raise ValueError("unbounded training")
    z = closed_groups(p)
    order = list(range(len(set(z))))
    random.Random(20270104).shuffle(order)
    keep = set(order[: len(order) // 2])
    a = _subset(p, [i for i, k in enumerate(z) if k in keep])
    t = _subset(p, [i for i, k in enumerate(z) if k not in keep])
    if (
        set(a.records) & set(t.records)
        or set(a.records) | set(t.records) != set(p.records)
        or len(a.annotation) + len(t.annotation) != len(p.annotation)
        or len(set(closed_groups(a))) != len(keep)
        or len(set(closed_groups(t))) != len(order) - len(keep)
    ):
        raise ValueError("split mismatch")
    present = [None not in r.text for r in a.records]
    support = {
        (i, j) in a.annotation for i, j in a.pairs() if present[i] and present[j]
    }
    if len(support) != 2:
        raise InsufficientFrame("missing dictionary class")
    return a, t


def additional(
    full: Population, train: Population, development: Population
) -> Population:
    """Check original component membership before selecting an additional test roster."""
    return _remaining(full, (train, development), 20270105)


class ThirdFrameShortage(InsufficientFrame):
    """Exhausted third-panel support after validating the preceding frames."""


def third(
    full: Population,
    train: Population,
    development: Population,
    additional_panel: Population,
) -> Population:
    """Reserve new complete components outside both prior evaluation rosters."""
    for p in (development, additional_panel):
        if len(p.records) > 512 or not 0 < len(p.annotation) < len(p.pairs()):
            raise ValueError("lost frozen panel")
    try:
        result = _remaining(full, (train, development, additional_panel), 20270107)
    except InsufficientFrame as error:
        raise ThirdFrameShortage("no remaining population") from error
    if not 0 < len(result.annotation) < len(result.pairs()):
        raise ThirdFrameShortage("insufficient test support")
    return result


def _remaining(
    full: Population, previous: tuple[Population, ...], key: int
) -> Population:
    if full.universe != "cross_source":
        raise ValueError("expected cross-file frame")
    global_id = {r.key: i for i, r in enumerate(full.records)}
    edges = full.annotation
    groups = defaultdict(list)
    z = splits.components(full)
    for i, k in enumerate(z):
        groups[k].append(i)
    excluded = set()
    for part in previous:
        if (
            len(part.records) > 512
            or part.pin != full.pin
            or part.universe != full.universe
            or any(
                r.key not in global_id or r != full.records[global_id[r.key]]
                for r in part.records
            )
        ):
            raise ValueError("changed frozen input")
        ids = [global_id[r.key] for r in part.records]
        used = {z[i] for i in ids}
        if (
            used & excluded
            or sum(len(groups[k]) for k in used) != len(ids)
            or any(
                ((i, j) in part.annotation)
                != (tuple(sorted((ids[i], ids[j]))) in edges)
                for i, j in part.pairs()
            )
        ):
            raise ValueError("incomplete or overlapping components")
        closed_groups(part)
        excluded.update(used)
    available = [k for k in groups if k not in excluded]
    random.Random(key).shuffle(available)
    rows = []
    for k in available:
        if len(rows) + len(groups[k]) > 512:
            break
        rows.extend(groups[k])
    if len(rows) < 2:
        raise InsufficientFrame("no additional population")
    result = splits._take(full, rows, key + 1)
    kept = {z[global_id[r.key]] for r in result.records}
    if (
        kept & excluded
        or sum(len(groups[k]) for k in kept) != len(rows)
        or len(set(closed_groups(result))) != len(kept)
    ):
        raise ValueError("incorrect additional components")
    return result
