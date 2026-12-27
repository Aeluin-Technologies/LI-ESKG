"""Scoped native Splink comparisons, including cross-batch candidate edges."""

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from math import isfinite

import duckdb
import splink
from splink import DuckDBAPI, Linker, SettingsCreator, block_on
from splink.blocking_analysis import count_comparisons_from_blocking_rules
from splink.comparison_library import ExactMatch, JaroWinklerAtThresholds
from splink.internals.splink_dataframe import SplinkDataFrame

from .adapter import (
    Rejection,
    Values,
    consistent_odds,
    database,
    register_projection,
    unsigned,
    validate,
)
from .adapter import project as _project
from .contracts import (
    BatchEvidence,
    Field,
    FuzzyCalibration,
    Pair,
    Record,
    Reference,
    Refused,
    Scope,
    Training,
)

RULES = ("name", "postcode", "prefix", "suffix", "token")
MAX_ROWS = 2048
MAX_PAIRS = 65536
type Check = Callable[[Scope], bool]
type Predictions = Sequence[Mapping[str, object]]
type Keys = tuple[str | None, ...]


def authorize(scope: Scope, model: FuzzyCalibration, active: Check) -> None:
    """Check all dependencies before extraction and before releasing scores."""
    validate(scope, model)
    if type(model) is not FuzzyCalibration or (
        type(model.name_near) is not Field
        or type(model.population) is not str
        or not 1 <= len(model.population) <= 128
        or not model.population.isprintable()
        or not model.population.strip()
    ):
        raise Rejection("model")
    for p, q in (
        (model.name.m, model.name_near.m),
        (model.name.u, model.name_near.u),
    ):
        if type(q) is not float or not 0 < q or not p < p + q < 1:
            raise Rejection("model")
    if splink.__version__ != "5.0.0" or duckdb.__version__ != "2.0.0":
        raise Rejection("version")
    if active(scope) is not True:
        raise Rejection("inactive")
    train = model.training
    if train is not None:
        if type(train) is not Training:
            raise Rejection("training")
        validate(train.scope, model)
        if (
            train.scope.pin == scope.pin
            or type(train.sha256) is not bytes
            or len(train.sha256) != 32
            or not any(train.sha256)
            or type(train.observations) is not tuple
            or not 2 <= len(train.observations) <= 256
            or not all(unsigned(i) for i in train.observations)
            or tuple(sorted(set(train.observations))) != train.observations
            or active(train.scope) is not True
        ):
            raise Rejection("training")


def _rules():
    return [block_on(column) for column in ("nm", "pc", "pre", "suf", "tok")]


def settings(model: FuzzyCalibration | None) -> SettingsCreator:
    """Train without fallback probabilities or use exactly the supplied law."""
    name = JaroWinklerAtThresholds("nm", 0.88)
    code = ExactMatch("pc")
    if model is not None:
        x, y = model.name, model.name_near
        name.configure(
            m_probabilities=[x.m, y.m, 1 - (x.m + y.m)],
            u_probabilities=[x.u, y.u, 1 - (x.u + y.u)],
            term_frequency_adjustments=model.name_frequency_adjustment,
        )
        code.configure(
            m_probabilities=[model.postcode.m, 1 - model.postcode.m],
            u_probabilities=[model.postcode.u, 1 - model.postcode.u],
        )
    config = SettingsCreator(
        link_type="dedupe_only",
        blocking_rules_to_generate_predictions=[*_rules()],
        comparisons=[name, code],
        retain_matching_columns=False,
    )
    if model is not None:
        config.probability_two_random_records_match = model.prior
    return config


def keys(fields: Values) -> Keys:
    """A fixed extraction profile. Missing keys never participate in a join."""
    name, code = fields
    if not name:
        return name, code, None, None, None
    token = max(name.split(), key=len, default="")
    return name, code, name[:4], name[-4:], token if len(token) >= 4 else None


def load_projection(
    db: duckdb.DuckDBPyConnection,
    rows: tuple[Keys, ...],
    fresh: frozenset[int],
    labels: tuple[int, ...] | None = None,
) -> DuckDBAPI:
    """Bind data as arrays, leaking neither host references nor user SQL."""
    db.execute(
        """CREATE TABLE projected AS SELECT
        unnest(?::BIGINT[]) AS unique_id,
        unnest(?::VARCHAR[]) AS nm, unnest(?::VARCHAR[]) AS pc,
        unnest(?::VARCHAR[]) AS pre, unnest(?::VARCHAR[]) AS suf,
        unnest(?::VARCHAR[]) AS tok, unnest(?::BOOLEAN[]) AS fresh,
        unnest(?::UBIGINT[]) AS truth""",
        [
            list(range(len(rows))),
            *[list(column) for column in zip(*rows, strict=True)],
            [i in fresh for i in range(len(rows))],
            list(labels) if labels is not None else [None] * len(rows),
        ],
    )
    return DuckDBAPI(db)


def _counts(
    target: SplinkDataFrame, earlier: SplinkDataFrame | None
) -> tuple[int, ...]:
    def count(
        frame: SplinkDataFrame | list[SplinkDataFrame],
    ) -> tuple[int, ...]:
        reports = count_comparisons_from_blocking_rules(
            frame,
            blocking_rules=_rules(),
            link_type="link_only" if isinstance(frame, list) else "dedupe_only",
            record_sample_proportion=1.0,
        )
        if len(reports) != len(RULES) or any(r["is_estimate"] for r in reports):
            raise Rejection("analysis")
        return tuple(r["marginal_comparison_count"] for r in reports)

    counts = count(target)
    if earlier is not None:
        cross = count([earlier, target])
        counts = tuple(a + b for a, b in zip(counts, cross, strict=True))
    if sum(counts) > MAX_PAIRS:
        raise Rejection("budget")
    return counts


def _score(
    linker: Linker,
    chunks: int,
    target: SplinkDataFrame,
    earlier: SplinkDataFrame | None,
    incremental: bool,
) -> Predictions:
    inference = linker.inference
    if not incremental:
        if chunks == 1:
            return inference.predict().as_record_list()
        return inference.predict(
            num_chunks_left=chunks, num_chunks_right=chunks
        ).as_record_list()
    within = inference.predict_within(target).as_record_list()
    if earlier is None:
        return within
    cross = inference.predict_between(earlier, target).as_record_list()
    return [*within, *cross]


def _decode(
    refs: tuple[Reference, ...],
    rows: tuple[Keys, ...],
    fresh: frozenset[int],
    counts: tuple[int, ...],
    scores: Predictions,
) -> tuple[Pair, ...]:
    pairs: dict[tuple[int, int], Pair] = {}
    actual = [0] * len(RULES)
    for row in scores:
        i, j = row.get("unique_id_l"), row.get("unique_id_r")
        p, w = row.get("match_probability"), row.get("match_weight")
        if (
            type(i) is not int
            or type(j) is not int
            or not 0 <= i < len(rows)
            or not 0 <= j < len(rows)
            or i == j
            or (i not in fresh and j not in fresh)
            or type(p) is not float
            or not 0 <= p <= 1
            or type(w) is not float
            or not isfinite(w)
            or not consistent_odds(p, w)
        ):
            raise Rejection("prediction")
        i, j = min(i, j), max(i, j)
        first = next(
            (
                k
                for k, (a, b) in enumerate(zip(rows[i], rows[j], strict=True))
                if a is not None and a == b
            ),
            None,
        )
        if (
            type(row.get("match_key")) is not str
            or first is None
            or row.get("match_key") != str(first)
            or (i, j) in pairs
        ):
            raise Rejection("prediction")
        actual[first] += 1
        pairs[i, j] = Pair(refs[i], refs[j], RULES[first], p, w)
    if tuple(actual) != counts:
        raise Rejection("incomplete")
    return tuple(pairs[k] for k in sorted(pairs))


def _predict(
    scope: Scope,
    existing: tuple[Record, ...] | None,
    incoming: tuple[Record, ...],
    model: FuzzyCalibration,
    active: Check,
    chunks: int,
) -> BatchEvidence:
    try:
        authorize(scope, model, active)
        if (
            type(chunks) is not int
            or not 1 <= chunks <= 8
            or type(incoming) is not tuple
            or (existing is not None and type(existing) is not tuple)
            or len(existing or ()) + len(incoming) > MAX_ROWS
        ):
            raise Rejection("budget")
        incremental = existing is not None
        new, fields, digest = _project(incoming, limit=MAX_ROWS)
        refs = new
        ids = tuple(ref.id for ref in new)
        if existing is not None:
            snapshots = tuple(
                Record(ref, *v) for ref, v in zip(new, fields, strict=True)
            )
            refs, fields, digest = _project(
                (*existing, *snapshots), limit=MAX_ROWS
            )
            digest = sha256(
                b"delta-v2\0" + digest + b"".join(i.to_bytes(8) for i in ids)
            ).digest()
        if model.training and set(model.training.observations).intersection(
            ref.id for ref in refs
        ):
            raise Rejection("overlap")
        pairs: tuple[Pair, ...] = ()
        counts = (0,) * len(RULES)
        if len(refs) >= 2 and ids:
            selected = set(ids)
            fresh = frozenset(
                i for i, ref in enumerate(refs) if ref.id in selected
            )
            rows = tuple(map(keys, fields))
            with database() as db:
                api = load_projection(db, rows, fresh)
                full = register_projection(api)
                target, earlier = full, None
                if existing:
                    db.execute(
                        "CREATE TABLE recent AS SELECT * "
                        "FROM projected WHERE fresh"
                    )
                    db.execute(
                        "CREATE TABLE prior_rows AS SELECT * "
                        "FROM projected WHERE NOT fresh"
                    )
                    target = register_projection(api, "recent")
                    earlier = register_projection(api, "prior_rows")
                counts = _counts(target, earlier)
                linker = Linker(full, settings(model), log_level=None)
                if incremental and model.name_frequency_adjustment:
                    linker.table_management.compute_tf_table("nm")
                scores = _score(linker, chunks, target, earlier, incremental)
                pairs = _decode(refs, rows, fresh, counts, scores)
        authorize(scope, model, active)
        mode = "delta" if incremental else "full"
        return BatchEvidence(
            scope,
            model,
            refs,
            digest,
            pairs,
            "splink-5.0.0/duckdb-2.0.0",
            f"li-splink/jw88-postcode/{mode}/v2",
            rule_counts=counts,
            incoming_ids=ids if incremental else (),
        )
    except Rejection as rejection:
        reason = rejection.reason
    except Exception:
        reason = "provider"
    raise Refused(reason)


def predict_batch(
    scope: Scope,
    records: tuple[Record, ...],
    model: FuzzyCalibration,
    active: Check,
    *,
    chunks: int = 1,
) -> BatchEvidence:
    """Return all unique blocked pairs, including cross-chunk predictions."""
    return _predict(scope, None, records, model, active, chunks)


def predict_incremental(
    scope: Scope,
    existing: tuple[Record, ...],
    incoming: tuple[Record, ...],
    model: FuzzyCalibration,
    active: Check,
) -> BatchEvidence:
    """Score only edges touching incoming rows using current full-view TF."""
    return _predict(scope, existing, incoming, model, active, 1)
