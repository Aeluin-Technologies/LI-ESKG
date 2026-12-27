"""Component-disjoint research partitions, including all positive transitive neighbours."""

from __future__ import annotations

import random
from collections import defaultdict

from .sources import Population


def components(population: Population) -> list[int]:
    """Group linked observations conservatively for separation, never for pair labelling."""
    parent = list(range(len(population.records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in sorted(population.annotation):
        x, y = find(i), find(j)
        parent[max(x, y)] = min(x, y)
    mapping = {}
    return [mapping.setdefault(find(i), len(mapping)) for i in range(len(parent))]


class InsufficientFrame(ValueError):
    """No comparable observations remain after disjoint separation."""


class UnverifiedGroups(ValueError):
    """Pair labels cannot establish the partition required by supervised fitting."""


def closed_groups(p: Population) -> list[int]:
    """Admit a bounded complete partition or a closed cross-file reference.

    The latter is conditional on treating the published components as entities,
    including an assumption of no additional within-file links.
    """
    if p.universe == "listed_pairs":
        raise UnverifiedGroups("no verified entities")
    unit = components(p)
    if any((unit[i] == unit[j]) != ((i, j) in p.annotation) for i, j in p.pairs()):
        raise UnverifiedGroups("inconsistent closure")
    return unit


def _take(p, rows, key, listed=None):
    rows = sorted(rows)
    random.Random(key).shuffle(rows)
    idx = {v: i for i, v in enumerate(rows)}

    def convert(edges):
        return frozenset(
            (min(idx[i], idx[j]), max(idx[i], idx[j]))
            for i, j in edges
            if i in idx and j in idx
        )

    return Population(
        tuple(p.records[i] for i in rows),
        convert(p.annotation if listed is None else p.annotation & listed),
        p.universe,
        p.pin,
        () if listed is None else (convert(listed),),
    )


def split_by_component(
    p: Population, key: int = 20261227
) -> tuple[Population, Population]:
    """Preserve official blocked test pairs and purge every exposed training component."""
    unit = components(p)
    groups = defaultdict(list)
    for i, group in enumerate(unit):
        groups[group].append(i)
    order = list(groups)
    random.Random(key).shuffle(order)

    def bounded(allowed):
        keep = set()
        for group in order:
            if group in allowed:
                if len(keep) + len(groups[group]) > 512:
                    break
                keep.update(groups[group])
        return keep

    if p.splits:
        train, validation, test = p.splits
        excluded = {unit[i] for edge in validation | test for i in edge}

        def select(edges, exclude, seed):
            allowed = {unit[i] for edge in edges for i in edge} - exclude
            keep = bounded(allowed)
            valid = frozenset((i, j) for i, j in edges if i in keep and j in keep)
            if not valid:
                raise InsufficientFrame("no disjoint listed pairs")
            return _take(p, {i for edge in valid for i in edge}, seed, valid)

        return select(train, excluded, key + 1), select(test, set(), key + 2)
    cut = len(order) // 2
    return _take(p, bounded(set(order[:cut])), key + 1), _take(
        p, bounded(set(order[cut:])), key + 2
    )
