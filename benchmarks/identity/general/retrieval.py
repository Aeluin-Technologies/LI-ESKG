"""Bounded inverted retrieval. Similarity scores never become probabilities."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import combinations
from math import comb
from time import perf_counter
from typing import Protocol

from .sources import Row


class Observable(Protocol):
    @property
    def fields(self) -> tuple[int | None, ...]: ...


def synthetic(rows: Sequence[Observable], gold: Sequence[int]) -> dict:
    """Union exact observed field agreements and report conditional misses."""
    n = len(rows)
    if not 2 <= n <= 864 or len(gold) != n or any(len(row.fields) != 3 for row in rows):
        raise ValueError("synthetic shape")
    hits = Counter()
    for j in range(3):
        postings = defaultdict(list)
        for i, row in enumerate(rows):
            value = row.fields[j]
            if value is not None:
                postings[value].append(i)
        for ids in postings.values():
            for pair in combinations(ids, 2):
                hits[pair] |= 1 << j
    total = sum(comb(k, 2) for k in Counter(gold).values())
    histogram = Counter(mask for (i, k), mask in hits.items() if gold[i] == gold[k])
    count = histogram.total()
    fields = []
    for j in range(3):
        direct = sum(c for mask, c in histogram.items() if mask & (1 << j))
        fields.append(
            {"hits": direct, "misses": total - direct, "exclusive": histogram[1 << j]}
        )
    return {
        "n": n,
        "possible": comb(n, 2),
        "candidates": len(hits),
        "recall": count / total if total else None,
        "misses": total - count,
        "fields": fields,
        "reduction": 1 - len(hits) / comb(n, 2),
        "passed": total > 0 and 100 * count >= 98 * total,
    }


def _index(rows, left, right, field, analyzer, k, bit, edges):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sparse_dot_topn import sp_matmul_topn

    before = perf_counter()
    strings = [r.text[field] or "" for r in rows]
    if sum(map(len, strings)) > 24_000_000:
        raise ValueError("text index limit")
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(3, 3) if analyzer == "char" else (1, 1),
        dtype=np.float32,
        token_pattern=r"(?u)\b\w+\b" if analyzer == "word" else None,
        sublinear_tf=True,
    )
    analyze = vectorizer.build_analyzer()
    if not any(analyze(s) for s in strings):
        return {"nnz": 0, "candidates": 0}
    index = vectorizer.fit_transform(strings)
    reference = index[right].T.tocsr()
    built = perf_counter()
    count = 0
    for start in range(0, len(left), 128):
        query = left[start : start + 128]
        result = sp_matmul_topn(
            index[query],
            reference,
            top_n=min(k, len(right)),
            threshold=0.0,
            n_threads=1,
        )
        for pos, i in enumerate(query):
            for col in result.indices[result.indptr[pos] : result.indptr[pos + 1]]:
                j = right[int(col)]
                pair = (min(i, j), max(i, j))
                edges[pair] = edges.get(pair, 0) | bit
                count += 1
    return {
        "nnz": int(index.nnz),
        "vocabulary": int(index.shape[1]),
        "candidates": count,
        "build_seconds": built - before,
        "query_seconds": perf_counter() - built,
    }


def _score(rows, edges):
    from itertools import batched

    import numpy as np
    from rapidfuzz import fuzz, process

    start = perf_counter()
    stats = []
    for field in (0, 1):
        scored = 0
        total = 0.0
        for batch in batched(edges, 8192):
            data = [
                (rows[i].text[field], rows[j].text[field])
                for i, j in batch
                if rows[i].text[field] and rows[j].text[field]
            ]
            if data:
                lvalues, rvalues = zip(*data, strict=True)
                scores = process.cpdist(
                    lvalues, rvalues, scorer=fuzz.token_sort_ratio, workers=1
                )
                total += float(np.sum(scores, dtype=np.float64))
                scored += len(data)
        stats.append(
            {
                "compared": scored,
                "missing": len(edges) - scored,
                "mean_similarity": total / scored if scored else None,
            }
        )
    return {
        "scored": len(edges),
        "score_fields": stats,
        "scoring_seconds": perf_counter() - start,
    }


def indexed(
    rows: tuple[Row, ...],
    gold: set[tuple[int, int]] | frozenset[tuple[int, int]],
    listed: frozenset[tuple[int, int]] | None,
) -> dict:
    """Cross-file index fitted on unlabelled rows, with full reference recall only when known."""
    left = [i for i, r in enumerate(rows) if r.source == 0]
    right = [i for i, r in enumerate(rows) if r.source == 1]
    if not (
        1 <= len(left) <= 3500
        and 1 <= len(right) <= 65000
        and len(left) + len(right) == len(rows)
    ):
        raise ValueError("index roster")
    edges = {}
    providers = {}
    for name, field, analyzer, k, bit in (
        ("title_words", 0, "word", 160, 1),
        ("title_chars", 0, "char", 110, 2),
        ("secondary_words", 1, "word", 112, 4),
    ):
        providers[name] = _index(rows, left, right, field, analyzer, k, bit, edges)
    metrics = _score(rows, edges)
    if any(
        not (0 <= i < j < len(rows) and rows[i].source != rows[j].source)
        for i, j in gold
    ):
        raise ValueError("invalid linkage truth")
    hits = Counter(edges.get(pair, 0) for pair in gold)
    for (name, provider), bit in zip(providers.items(), (1, 2, 4), strict=True):
        provider.update(
            exclusive=hits[bit],
            misses=sum(v for mask, v in hits.items() if not mask & bit),
        )
    possible = len(left) * len(right)
    recall = 1 - hits[0] / len(gold) if gold else None
    reduction = 1 - len(edges) / possible
    missing_fields = [
        sum(
            not rows[i].text[f] or not rows[j].text[f]
            for i, j in gold
            if (i, j) not in edges
        )
        for f in (0, 1)
    ]
    return {
        "n": len(rows),
        "possible": possible,
        "hits": len(gold) - hits[0],
        "misses": hits[0],
        "missing_fields_on_misses": missing_fields,
        "recall": recall,
        "reduction": reduction,
        "candidates": len(edges),
        "providers": providers,
        "listed_candidates": len(listed.intersection(edges))
        if listed is not None
        else None,
        "passed": listed is None
        and recall is not None
        and recall >= 0.99
        and (len(rows) != 66879 or (reduction >= 0.99 and len(edges) < 1_000_000)),
        **metrics,
    }
