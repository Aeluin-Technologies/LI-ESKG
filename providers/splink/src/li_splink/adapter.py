"""A fresh in-memory Splink 5 request within a reusable Python worker."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from json import dumps
from math import comb, exp2, isclose, isfinite, ulp
from typing import Literal, Protocol

import duckdb
import splink
from splink import DuckDBAPI, Linker, SettingsCreator, block_on
from splink.comparison_library import ExactMatch

from .contracts import (
    Calibration,
    Evidence,
    Field,
    Pair,
    Record,
    Reference,
    Refused,
    Scope,
)

_MAX_ROWS = 256
type Values = tuple[str | None, str | None]


class Rejection(Exception):
    """Private adapter refusal, distinct from untrusted callback failures."""

    @property
    def reason(self) -> str:
        """Limit public diagnostics even if a callback raises this class."""
        code: object = self.args[0] if self.args else None
        if type(code) is str and code in {
            "analysis",
            "budget",
            "field",
            "inactive",
            "incomplete",
            "model",
            "observation",
            "overlap",
            "prediction",
            "scope",
            "support",
            "training",
            "version",
        }:
            return code
        return "provider"


class _Registry[T](Protocol):
    """Use only Splink's table-name overload, without optional pandas types."""

    def register(self, table: str) -> T: ...


def register_projection[T](
    source: _Registry[T],
    table: Literal[
        "projected", "recent", "prior_rows", "candidate_pairs"
    ] = "projected",
) -> T:
    """Use only the fixed table-name overload, including in native checks."""
    return source.register(table)


def unsigned(value: int) -> bool:
    """Accept only native integer coordinates from the u64 domain."""
    return type(value) is int and 0 <= value < 2**64


def validate(scope: Scope, model: Calibration) -> None:
    """Check host pins and the shared probability domains."""
    if (
        type(scope) is not Scope
        or type(scope.pin) is not bytes
        or len(scope.pin) != 32
        or not any(scope.pin)
        or not unsigned(scope.host_snapshot)
        or not unsigned(scope.candidate_snapshot)
    ):
        raise Rejection("scope")
    for number in (
        model.provider_id,
        model.model_version,
        model.calibration_id,
    ):
        if not unsigned(number) or number == 0:
            raise Rejection("model")
    if (
        type(model.name_frequency_adjustment) is not bool
        or type(model.name) is not Field
        or type(model.postcode) is not Field
    ):
        raise Rejection("model")
    for p in (
        model.prior,
        model.name.m,
        model.name.u,
        model.postcode.m,
        model.postcode.u,
    ):
        if type(p) is not float or not 0 < p < 1 or 1 - p == 1:
            raise Rejection("model")


def _value(value: str | None) -> str | None:
    if value is None:
        return None
    if type(value) is not str or len(value) > 512 or "\x00" in value:
        raise Rejection("field")
    return value.strip() or None


def project(
    records: tuple[Record, ...],
    *,
    limit: int = _MAX_ROWS,
) -> tuple[tuple[Reference, ...], tuple[Values, ...], bytes]:
    """Snapshot getter values once and bind sorted references to fields."""
    if type(records) is not tuple or len(records) > limit:
        raise Rejection("budget")
    rows: dict[int, tuple[Reference, Values]] = {}
    for record in records:
        obs = record.observation
        ref = Reference(obs.id, obs.source, obs.content_hash)
        if (
            not unsigned(ref.id)
            or not unsigned(ref.source)
            or type(ref.content_hash) is not bytes
            or len(ref.content_hash) != 32
            or ref.id in rows
        ):
            raise Rejection("observation")
        rows[ref.id] = (ref, (_value(record.name), _value(record.postcode)))
    ordered = [rows[i] for i in sorted(rows)]
    digest = sha256()
    for ref, fields in ordered:
        digest.update(
            dumps(
                [ref.id, ref.source, ref.content_hash.hex(), *fields],
                separators=(",", ":"),
            ).encode()
        )
        digest.update(b"\n")
    return (
        tuple(ref for ref, _ in ordered),
        tuple(v for _, v in ordered),
        digest.digest(),
    )


def _settings(model: Calibration) -> SettingsCreator:
    def comparison(column: str, field: Field, tf: bool = False):
        return ExactMatch(column).configure(
            m_probabilities=[field.m, 1 - field.m],
            u_probabilities=[field.u, 1 - field.u],
            term_frequency_adjustments=tf,
        )

    return SettingsCreator(
        link_type="dedupe_only",
        blocking_rules_to_generate_predictions=[block_on("nm"), block_on("pc")],
        comparisons=[
            comparison("nm", model.name, model.name_frequency_adjustment),
            comparison("pc", model.postcode),
        ],
        probability_two_random_records_match=model.prior,
        retain_matching_columns=False,
    )


def _predictions(
    fields: tuple[Values, ...], model: Calibration
) -> Sequence[Mapping[str, object]]:
    if len(fields) < 2:
        return ()
    with database() as db:
        db.execute(
            """CREATE TABLE projected AS SELECT
            unnest(?::BIGINT[]) AS unique_id,
            unnest(?::VARCHAR[]) AS nm, unnest(?::VARCHAR[]) AS pc""",
            [
                list(range(len(fields))),
                [a for a, _ in fields],
                [b for _, b in fields],
            ],
        )
        frame = register_projection(DuckDBAPI(db))
        linker = Linker(frame, _settings(model), log_level=None)
        return linker.inference.predict().as_record_list()


def database() -> duckdb.DuckDBPyConnection:
    """Open one isolated in-memory connection with no external access."""
    return duckdb.connect(
        ":memory:",
        config={
            "threads": 1,
            "memory_limit": "128MB",
            "max_temp_directory_size": "0B",
            "enable_external_access": "false",
        },
    )


def consistent_odds(probability: float, weight: float) -> bool:
    """Check only the two representations of one returned prediction."""
    tail = exp2(-abs(weight))
    expected = (1.0 if weight >= 0 else tail) / (1.0 + tail)
    if probability in (0.0, 1.0) or expected in (0.0, 1.0):
        return probability == expected
    # Allow binary64 rounding in POWER versus exp2, addition and division.
    # No absolute floor: tiny probabilities must still agree relatively.
    return isclose(probability, expected, rel_tol=8 * ulp(1.0), abs_tol=0.0)


def _first_rule(left: Values, right: Values) -> str | None:
    """Validate precedence on an emitted edge using its projected values."""
    if left[0] is not None and left[0] == right[0]:
        return "0"
    if left[1] is not None and left[1] == right[1]:
        return "1"
    return None


def _expected_pairs(fields: tuple[Values, ...]) -> int:
    """Verify cardinality for the two exact blocks without generating pairs.

    Under SQL equality NULL never contributes. A pair in both blocks is
    counted twice, so subtract the nonmissing joint cardinality once.
    """
    names = Counter(a for a, _ in fields if a is not None)
    codes = Counter(b for _, b in fields if b is not None)
    both = Counter((a, b) for a, b in fields if a is not None and b is not None)
    return (
        sum(comb(n, 2) for n in names.values())
        + sum(comb(n, 2) for n in codes.values())
        - sum(comb(n, 2) for n in both.values())
    )


def _decode(
    refs: tuple[Reference, ...],
    fields: tuple[Values, ...],
    rows: Sequence[Mapping[str, object]],
) -> tuple[Pair, ...]:
    pairs: dict[tuple[int, int], Pair] = {}
    for row in rows:
        i, j = row.get("unique_id_l"), row.get("unique_id_r")
        rule = row.get("match_key")
        p, w = row.get("match_probability"), row.get("match_weight")
        if (
            type(i) is not int
            or type(j) is not int
            or not 0 <= i < j < len(refs)
            or (i, j) in pairs
            or type(rule) is not str
            or rule != _first_rule(fields[i], fields[j])
            or type(p) is not float
            or not 0 <= p <= 1
            or type(w) is not float
            or not isfinite(w)
            or not consistent_odds(p, w)
        ):
            raise Rejection("prediction")
        pairs[i, j] = Pair(
            refs[i], refs[j], "name" if rule == "0" else "postcode", p, w
        )
    # Each returned key is already unique and eligible. Matching cardinality
    # therefore proves equality with the full set of eligible keys.
    if len(pairs) != _expected_pairs(fields):
        raise Rejection("incomplete")
    return tuple(pairs[k] for k in sorted(pairs))


def predict(
    scope: Scope,
    records: tuple[Record, ...],
    model: Calibration,
    active: Callable[[Scope], bool],
) -> Evidence:
    """Return all blocked predictions or raise Refused without a partial result.

    The host supplies one complete permitted projection, attests its model and
    checks its generation via active. Fence publication separately.
    """
    try:
        if type(model) is not Calibration:
            raise Rejection("model")
        validate(scope, model)
        if active(scope) is not True:
            raise Rejection("inactive")
        if splink.__version__ != "5.0.0" or duckdb.__version__ != "2.0.0":
            raise Rejection("version")
        refs, fields, digest = project(records)
        pairs = _decode(refs, fields, _predictions(fields, model))
        if active(scope) is not True:
            raise Rejection("inactive")
        return Evidence(
            scope, model, refs, digest, pairs, "splink-5.0.0/duckdb-2.0.0"
        )
    except Rejection as rejection:
        reason = rejection.reason
    except Exception:
        # Raise outside the handler. Backend diagnostics can contain field data.
        reason = "provider"
    raise Refused(reason)
