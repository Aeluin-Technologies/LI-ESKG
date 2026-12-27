"""A bounded scheduling experiment downstream of the frozen retrieval union."""

from collections.abc import Iterable
from dataclasses import replace

from li_splink import Field
from li_splink.bridge import Plan
from retrieval import Pair, Row


def words(row: Row) -> Row:
    """Versioned projection for order-independent name tokens."""
    return replace(row, name=" ".join(sorted(row.name.split())))


def schedule(
    rows: tuple[Row, ...], support: Iterable[Pair]
) -> tuple[tuple[int, ...], ...]:
    """Pack likely competitors into exact problems without deciding any link."""
    tokens = [
        {r.name[i : i + 3] for i in range(len(r.name) - 2)} for r in map(words, rows)
    ]

    def rank(i: int, j: int) -> float:
        a, b = rows[i], rows[j]
        code = bool(a.code and a.code == b.code)
        context = len(set(a.context).intersection(b.context))
        shared = len(tokens[i] & tokens[j])
        dice = 2 * shared / max(1, len(tokens[i]) + len(tokens[j]))
        return dice + 0.30 * code + 0.20 * context

    ordered = sorted((-rank(i, j), i, j) for i, j in support)
    groups = [(i,) for i in range(len(rows))]
    for negative, i, j in ordered:
        if negative > -0.55:
            break
        left, right = groups[i], groups[j]
        if left == right or len(left) + len(right) > 5:
            continue
        joined = tuple(sorted(left + right))
        for index in joined:
            groups[index] = joined
    return tuple(sorted(set(groups)))


def profile(plan: Plan) -> Plan:
    """Fixed illustrative coefficients. No estimation on test outcomes."""
    model = replace(
        plan.model,
        name=Field(0.55, 0.0005),
        name_near=Field(0.35, 0.005),
        name_frequency_adjustment=False,
        model_version=22,
        calibration_id=23,
    )
    return replace(plan, model=model, block_weight=0.75)


def diffuse(size: int, same: float) -> float:
    """Pair marginal of a separate 5% exchangeable contamination experiment."""
    return 0.95 * same + 0.05 / size
