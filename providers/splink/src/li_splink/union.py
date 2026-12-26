"""Rescore an authorized multimodal candidate union using Splink 5."""

from math import comb, isfinite

from splink import Linker

from .adapter import (
    Rejection,
    consistent_odds,
    database,
    project,
    register_projection,
)
from .contracts import (
    BatchEvidence,
    FuzzyCalibration,
    Pair,
    Record,
    Reference,
    Refused,
    Scope,
)
from .fuzzy import (
    RULES,
    Check,
    Keys,
    Predictions,
    authorize,
    keys,
    load_projection,
    settings,
)

type Positions = tuple[tuple[int, int], ...]
_UNION_RULES = (*RULES, "supplemental")


def _validate(size: int, pairs: Positions) -> None:
    if type(pairs) is not tuple or len(pairs) > comb(size, 2):
        raise Rejection("budget")
    for pair in pairs:
        if type(pair) is not tuple or len(pair) != 2:
            raise Rejection("prediction")
        i, j = pair
        if type(i) is not int or type(j) is not int or not 0 <= i < j < size:
            raise Rejection("prediction")
    if len(set(pairs)) != len(pairs):
        raise Rejection("prediction")


def _score(
    rows: tuple[Keys, ...],
    model: FuzzyCalibration,
    pairs: Positions,
    rules: tuple[int, ...],
    counts: tuple[int, ...],
) -> Predictions:
    with database() as db:
        api = load_projection(db, rows, frozenset(range(len(rows))))
        linker = Linker(
            register_projection(api), settings(model), log_level=None
        )
        analysis = (
            linker.blocking_analysis.count_comparisons_from_blocking_rules(
                record_sample_proportion=1.0,
            )
        )
        if any(r["is_estimate"] for r in analysis) or counts[:-1] != tuple(
            r["marginal_comparison_count"] for r in analysis
        ):
            raise Rejection("incomplete")
        if not pairs:
            return ()
        if model.name_frequency_adjustment:
            # Registered blocking tables may prune unused input rows.
            linker.table_management.compute_tf_table("nm")
        db.execute(
            """CREATE TABLE candidate_pairs AS SELECT
            unnest(?::BIGINT[]) AS join_key_l,
            unnest(?::BIGINT[]) AS join_key_r,
            unnest(?::VARCHAR[]) AS match_key""",
            [
                [i for i, _ in pairs],
                [j for _, j in pairs],
                list(map(str, rules)),
            ],
        )
        linker.table_management.register_blocked_pairs_for_predict(
            register_projection(api, "candidate_pairs")
        )
        return linker.inference.predict().as_record_list()


def _decode(
    refs: tuple[Reference, ...],
    pairs: Positions,
    rules: tuple[int, ...],
    scores: Predictions,
) -> tuple[Pair, ...]:
    pending = dict(zip(pairs, rules, strict=True))
    output: dict[tuple[int, int], Pair] = {}
    for row in scores:
        i, j = row.get("unique_id_l"), row.get("unique_id_r")
        p, w = row.get("match_probability"), row.get("match_weight")
        if type(i) is not int or type(j) is not int:
            raise Rejection("prediction")
        rule = pending.pop((i, j), None)
        if (
            rule is None
            or type(row.get("match_key")) is not str
            or row.get("match_key") != str(rule)
            or type(p) is not float
            or not 0 <= p <= 1
            or type(w) is not float
            or not isfinite(w)
            or not consistent_odds(p, w)
        ):
            raise Rejection("prediction")
        output[i, j] = Pair(refs[i], refs[j], _UNION_RULES[rule], p, w)
    if pending:
        raise Rejection("incomplete")
    return tuple(output[k] for k in sorted(output))


def predict_union(
    scope: Scope,
    records: tuple[Record, ...],
    model: FuzzyCalibration,
    active: Check,
    pairs: Positions,
) -> BatchEvidence:
    """Score a complete union of canonical positions in a sorted roster.

    Supply all Splink candidates and the additional authorized edges as
    distinct zero-based (i, j) pairs with i < j and at most 256 records.
    The host binds the union and all producer dependencies into the scope.
    """
    return _union(scope, records, model, active, pairs, panel=False)


def predict_panel(
    scope: Scope,
    records: tuple[Record, ...],
    model: FuzzyCalibration,
    active: Check,
    pairs: Positions,
) -> BatchEvidence:
    """Public research profile, up to 512 records and 65,536 pairs.

    Never submit this output to the journal's 256-record energy model.
    """
    return _union(scope, records, model, active, pairs, panel=True)


def _union(
    scope: Scope,
    records: tuple[Record, ...],
    model: FuzzyCalibration,
    active: Check,
    pairs: Positions,
    *,
    panel: bool,
) -> BatchEvidence:
    try:
        authorize(scope, model, active)
        if panel and len(pairs) > 65536:
            raise Rejection("budget")
        refs, fields, digest = project(records, limit=512 if panel else 256)
        _validate(len(refs), pairs)
        if model.training and set(model.training.observations).intersection(
            ref.id for ref in refs
        ):
            raise Rejection("overlap")
        rows = tuple(map(keys, fields))
        rules = tuple(
            next(
                (
                    k
                    for k, (a, b) in enumerate(
                        zip(rows[i], rows[j], strict=True)
                    )
                    if a is not None and a == b
                ),
                len(RULES),
            )
            for i, j in pairs
        )
        counts = tuple(rules.count(k) for k in range(len(_UNION_RULES)))
        scores = (
            _score(rows, model, pairs, rules, counts) if len(rows) > 1 else ()
        )
        predictions = _decode(refs, pairs, rules, scores)
        authorize(scope, model, active)
        return BatchEvidence(
            scope,
            model,
            refs,
            digest,
            predictions,
            "splink-5.0.0/duckdb-2.0.0",
            "li-splink/jw88-postcode/panel/v1"
            if panel
            else "li-splink/jw88-postcode/union/v2",
            rule_counts=counts,
            incoming_ids=(),
        )
    except Rejection as rejection:
        reason = rejection.reason
    except Exception:
        reason = "provider"
    raise Refused(reason)
