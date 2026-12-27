"""R1 retrieval accounting. No inference, posterior exclusion or publication."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from math import comb
from statistics import fmean
from time import perf_counter

from .scale import usage
from .simulation import Population, Row, generate


def offers(
    rows: tuple[Row, ...], scenario: int, fallback: bool
) -> Iterator[tuple[int, int, int, list[int]]]:
    """Stream upper triangles with one bit per possible right-hand record."""
    n = len(rows)
    if not 2 <= n <= 864 or scenario not in range(1, 17) or type(fallback) is not bool:
        raise ValueError("invalid design")
    full = (1 << n) - 1
    missing = 0
    sources = [0, 0]
    postings = defaultdict(int)
    for i, r in enumerate(rows):
        if r.source not in (0, 1) or len(r.fields) != 3:
            raise ValueError("invalid source or fields")
        bit = 1 << i
        sources[r.source] |= bit
        for f, value in enumerate(r.fields):
            if value is None:
                missing |= bit
            else:
                postings[f, value] |= bit
    for i, r in enumerate(rows):
        suffix = full ^ ((1 << (i + 1)) - 1)
        fields = [postings.get((f, x), 0) & suffix for f, x in enumerate(r.fields)]
        base = fields[0] | fields[1] | fields[2]
        rescue = suffix if fallback or missing & (1 << i) else base | (missing & suffix)
        frame = (
            full
            if scenario == 15
            else sources[r.source if scenario == 14 else 1 - r.source]
        )
        yield base, rescue, frame & suffix, fields


def calibrate(training: Population) -> bool:
    """Veto attribute pruning after any completely observed positive miss."""
    if training.split != "rescue_train" or training.track != "panel":
        raise ValueError("not a training fold")
    positive = defaultdict(int)
    for i, g in enumerate(training.gold):
        positive[g] |= 1 << i
    return any(
        positive[training.gold[i]] & ~((1 << (i + 1)) - 1) & ~rescued
        for i, (_, rescued, _, _) in enumerate(
            offers(training.rows, training.scenario, False)
        )
    )


def measurement(
    n: int, count: int, found: int, true: int, limit: int, minimum: int = 0
) -> dict:
    possible = comb(n, 2)
    if (
        not 0 <= found <= min(count, true)
        or not true <= possible
        or not 0 <= count <= possible
        or not true
    ):
        raise ValueError("invalid counts")
    return {
        "possible": possible,
        "count": count,
        "true": true,
        "hits": found,
        "misses": true - found,
        "recall": found / true,
        "reduction": 1 - count / possible,
        "recall_failed": 100 * found < limit * true,
        "reduction_failed": 100 * (possible - count) < minimum * possible,
    }


def categorical(pop: Population, fallback: bool) -> dict:
    """Evaluate every simulated true link under the same test frame."""
    if pop.split != "rescue_test" or pop.track != "panel":
        raise ValueError("not a test fold")
    n = len(pop.rows)
    sources = Counter(r.source for r in pop.rows)
    cross = sources[0] * sources[1]
    expected = {14: comb(n, 2) - cross, 15: comb(n, 2)}.get(pop.scenario, cross)
    positive = defaultdict(int)
    for i, g in enumerate(pop.gold):
        positive[g] |= 1 << i
    true = sum(comb(m.bit_count(), 2) for m in positive.values())
    counts = Counter()
    hits = Counter()
    admissible = 0
    for i, (base, rescued, allowed, fields) in enumerate(
        offers(pop.rows, pop.scenario, fallback)
    ):
        target = positive[pop.gold[i]] & ~((1 << (i + 1)) - 1)
        if target & ~allowed or base & ~rescued:
            raise ValueError("invalid structural exclusion")
        admissible += allowed.bit_count()
        for key, edges in (
            ("base", base),
            ("rescued", rescued),
            ("design", rescued & allowed),
            ("field0", fields[0]),
            ("field1", fields[1]),
            ("field2", fields[2]),
        ):
            counts[key] += edges.bit_count()
            hits[key] += (edges & target).bit_count()
    if admissible != expected or hits["design"] != hits["rescued"]:
        raise ValueError("frame mismatch")
    return {
        "fallback": fallback,
        "admissible": admissible,
        "metrics": {k: measurement(n, v, hits[k], true, 98) for k, v in counts.items()},
    }


def aggregate(outcomes: list[dict]) -> dict:
    """Compute panel gates before summarizing. Retain all paired failures."""
    if len(outcomes) != 100:
        raise ValueError("incomplete replicate grid")
    results = {}
    for key in outcomes[0]["metrics"]:
        rows = [o["metrics"][key] for o in outcomes]
        results[key] = {
            "mean_recall": fmean(r["recall"] for r in rows),
            "min_recall": min(r["recall"] for r in rows),
            "mean_reduction": fmean(r["reduction"] for r in rows),
            "min_reduction": min(r["reduction"] for r in rows),
            "misses": sum(r["misses"] for r in rows),
            "total_candidates": sum(r["count"] for r in rows),
            "full_frame": sum(r["possible"] == r["count"] for r in rows),
            "below_recall": [i for i, r in enumerate(rows) if r["recall_failed"]],
        }
    base = [o["metrics"]["base"] for o in outcomes]
    result = {
        "replicates": len(base),
        "possible": sum(r["possible"] for r in base),
        "links": sum(r["true"] for r in base),
        "metrics": results,
        "additional_comparisons": results["rescued"]["total_candidates"]
        - results["base"]["total_candidates"],
        "recovered_links": results["base"]["misses"] - results["rescued"]["misses"],
    }
    if "design" in results:
        result.update(
            fallback=sum(o["fallback"] for o in outcomes),
            admissible=sum(o["admissible"] for o in outcomes),
            unpruned=sum(
                o["admissible"] == o["metrics"]["design"]["count"] for o in outcomes
            ),
            mean_attribute_reduction=fmean(
                1 - o["metrics"]["design"]["count"] / o["admissible"] for o in outcomes
            ),
        )
    else:
        result.update(missing_names=sum(o["missing_names"] for o in outcomes))
    return result


def names(n: int, edges: set[tuple[int, int]], missing: set[int]) -> Iterator[int]:
    """Expand only the missing-name incidence union with the indexed graph."""
    if (
        not 2 <= n <= 512
        or any(not 0 <= i < n for i in missing)
        or any(not 0 <= i < j < n for i, j in edges)
    ):
        raise ValueError("invalid index")
    full = (1 << n) - 1
    absent = sum(1 << i for i in missing)
    adjacency = defaultdict(list)
    for i, j in edges:
        adjacency[i].append(j)
    for i in range(n):
        suffix = full ^ ((1 << (i + 1)) - 1)
        yield (
            suffix
            if i in missing
            else (absent & suffix) | sum(1 << j for j in adjacency[i])
        )


def indexed(rows, name):
    """Reuse structured keys and Rust postings with a separate unscored pin."""
    import licorne
    import population_candidates as pc
    from li_splink import Record, Reference

    if not 2 <= len(rows) <= 512 or any(
        len(r.context) > 512
        or any(not term or len(term) > 512 for term in r.context)
        or len(r.name) > 512
        or len(r.code) > 512
        for r in rows
    ):
        raise ValueError("projection budget")
    revisions = tuple(pc._digest((r.name, r.code, r.context)) for r in rows)
    records = tuple(
        Record(Reference(i, 1, revision), r.name, r.code)
        for i, (r, revision) in enumerate(zip(rows, revisions, strict=True))
    )
    structured = set(pc._structured(records))
    pin = pc._digest(["R1-unscored", pc.PROFILE, name, [r.hex() for r in revisions]])
    edges, _ = licorne.indexed_retrieval(
        pin,
        revisions,
        tuple(sorted(structured)),
        pc.documents(rows, pc.FieldSchema.NAME),
        pc.encode(r.context for r in rows),
    )
    support = {(i, j): frozenset(pc.CHANNELS[k] for k in ids) for i, j, ids in edges}
    if (
        len(edges) != len(support)
        or {e for e, t in support.items() if "splink" in t} != structured
    ):
        raise ValueError("base support")
    return support


def panel(pop, *, reused=False):
    import population_candidates as pc

    support = indexed(pop.rows, pop.name)
    if reused:
        control = pc.extract(pop.name, pop.rows)
        if {
            e: t.intersection(pc.CHANNELS.values()) for e, t in control.support.items()
        } != support:
            raise ValueError("indexed base parity")
    n = len(pop.rows)
    missing = {i for i, r in enumerate(pop.rows) if not r.name}
    edges = set(support)
    m = len(missing)
    extra = (
        m * (n - m) + comb(m, 2) - sum(i in missing or j in missing for i, j in edges)
    )
    total = found = 0
    reference = defaultdict(int)
    for i, j in pop.truth:
        reference[i] |= 1 << j
    for i, mask in enumerate(names(n, edges, missing)):
        total += mask.bit_count()
        found += (mask & reference[i]).bit_count()
    if total != len(edges) + extra or found < len(edges & pop.truth):
        raise ValueError("incorrect incidence union")
    real = pop.name in ("sn", "restaurant")

    def score(pairs):
        return measurement(
            n,
            len(pairs),
            len(pairs & pop.truth),
            len(pop.truth),
            99 if real else 98,
            {"sn": 65, "restaurant": 85}.get(pop.name, 0),
        )

    metrics = {
        key: score({e for e, tags in support.items() if key in tags})
        for key in pc.CHANNELS.values()
    }
    metrics["base"] = score(edges)
    metrics["rescued"] = measurement(
        n,
        total,
        found,
        len(pop.truth),
        99 if real else 98,
        {"sn": 65, "restaurant": 85}.get(pop.name, 0),
    )
    return {"missing_names": m, "extra": extra, "metrics": metrics}


def run(track: str) -> dict:
    start = perf_counter()
    if track == "fields":
        data = {}
        for k in range(1, 17):
            results = []
            for rep in range(100):
                fallback = calibrate(generate(k, rep, "panel", "rescue_train"))
                results.append(
                    categorical(generate(k, rep, "panel", "rescue_test"), fallback)
                )
            data[k] = aggregate(results)
    elif track == "names":
        from ordered import panels
        from retrieval import synthetic
        from retrieval_v2 import synthetic_holdout

        data = {
            "reused": {p.name: panel(p, reused=True) for _, p in panels()},
            "triples": aggregate(
                [panel(synthetic(seed=20261300 + i)) for i in range(100)]
            ),
            "pairs": aggregate(
                [panel(synthetic_holdout(seed=20261400 + i)) for i in range(100)]
            ),
        }
    else:
        raise ValueError("invalid R1 track")
    return {
        "protocol": "R1",
        "track": track,
        "results": data,
        "usage": usage(),
        "seconds": perf_counter() - start,
        "eligible": False,
        "abstain": True,
        "publication": False,
    }


if __name__ == "__main__":
    sys.excepthook = lambda *_: print(
        "private retrieval evaluation failed", file=sys.stderr
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("track", choices=["fields", "names"])
    print(json.dumps(run(parser.parse_args().track), allow_nan=False))
