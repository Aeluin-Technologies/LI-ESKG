"""Finite supervised estimation with complete labels and no silent defaults."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
from math import comb, isclose
from typing import TypeGuard

from splink import Linker, block_on

from .adapter import Rejection, database, project, register_projection, unsigned
from .contracts import Field, FuzzyCalibration, Record, Refused, Scope, Training
from .fuzzy import Check, authorize, keys, load_projection, settings


def _count(value: object, size: int) -> int:
    if type(value) is not float or not 0 < value < 1:
        raise Rejection("support")
    count = round(value * size)
    if not 0 < count < size or not isclose(value, count / size, rel_tol=1e-12):
        raise Rejection("support")
    return count


def _array(value: object) -> TypeGuard[Sequence[object]]:
    return type(value) is list


def _record(value: object) -> TypeGuard[Mapping[object, object]]:
    return type(value) is dict


def _levels(
    column: object,
    expected: str,
    total: int,
    positive: int,
) -> tuple[Field, ...]:
    if not _record(column) or column.get("output_column_name") != expected:
        raise Rejection("support")
    levels = column.get("comparison_levels")
    if not _array(levels) or not levels:
        raise Rejection("support")
    missing = levels[0]
    if not _record(missing) or missing.get("is_null_level") is not True:
        raise Rejection("support")
    negative = total - positive
    fields: list[Field] = []
    matches = nonmatches = 0
    for level in levels[1:]:
        if not _record(level):
            raise Rejection("support")
        matched = _count(level.get("m_probability"), positive)
        other = _count(level.get("u_probability"), total) - matched
        if not 0 < other < negative:
            raise Rejection("support")
        matches += matched
        nonmatches += other
        fields.append(Field(matched / positive, other / negative))
    if matches != positive or nonmatches != negative:
        raise Rejection("support")
    return tuple(fields)


def estimate(
    scope: Scope,
    labelled: tuple[tuple[Record, int], ...],
    template: FuzzyCalibration,
    active: Check,
) -> FuzzyCalibration:
    """Fit complete records. Host approval of the law is separate.

    The template supplies the new model identifiers, population and TF choice.
    Its numeric probabilities are neither fitted priors nor fallback values.
    """
    try:
        authorize(scope, template, active)
        if (
            template.training is not None
            or type(labelled) is not tuple
            or not 2 <= len(labelled) <= 256
        ):
            raise Rejection("training")
        snapshots: list[Record] = []
        truth: dict[int, int] = {}
        for record, label in labelled:
            if not unsigned(label):
                raise Rejection("training")
            (ref,), (values,), _ = project((record,))
            if None in values:
                raise Rejection("training")
            snapshots.append(Record(ref, *values))
            truth[ref.id] = label
        refs, fields, digest = project(tuple(snapshots))
        ids = tuple(ref.id for ref in refs)
        labels = tuple(truth[i] for i in ids)
        training = Training(
            scope,
            sha256(digest + b"".join(v.to_bytes(8) for v in labels)).digest(),
            ids,
        )
        total = comb(len(ids), 2)
        matches = sum(comb(n, 2) for n in Counter(labels).values())
        if not 0 < matches < total:
            raise Rejection("support")
        with database() as db:
            api = load_projection(
                db, tuple(map(keys, fields)), frozenset(), labels
            )
            linker = Linker(
                register_projection(api), settings(None), log_level=None
            )
            linker.training.estimate_probability_two_random_records_match(
                [block_on("truth")],
                recall=1.0,
            )
            linker.training.estimate_u_using_random_sampling(
                max_pairs=total, seed=1, min_count_per_level=None, num_chunks=1
            )
            linker.training.estimate_m_from_label_column("truth")
            fitted: Mapping[str, object] = linker.misc.save_model_to_json()
            positive = _count(
                fitted["probability_two_random_records_match"], total
            )
            columns: object = fitted["comparisons"]
            if positive != matches or not _array(columns) or len(columns) != 2:
                raise Rejection("support")
            name, code = columns
            exact, near, _ = _levels(name, "nm", total, positive)
            postcode, _ = _levels(code, "pc", total, positive)
        authorize(scope, template, active)
        return replace(
            template,
            prior=positive / total,
            name=exact,
            name_near=near,
            postcode=postcode,
            training=training,
        )
    except Rejection as rejection:
        reason = rejection.reason
    except Exception:
        reason = "provider"
    raise Refused(reason)
