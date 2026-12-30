from collections.abc import Sequence
from decimal import Decimal

from neurons.validator.utils.common.distribution_scoring import NOT_WITHIN_HORIZON

# one outcome per day of the horizon and one for "not reported"
OUTCOMES = NOT_WITHIN_HORIZON

UNIFORM = [Decimal(1) / OUTCOMES] * OUTCOMES
NEGLIGIBLE = Decimal("1e-25")


def on_one_outcome(chance: str, outcome: int = 0) -> list[Decimal]:
    price = [(1 - Decimal(chance)) / (OUTCOMES - 1)] * OUTCOMES
    price[outcome] = Decimal(chance)
    return price


def same(one: Decimal, other: Decimal | int) -> bool:
    return abs(one - other) < NEGLIGIBLE


def all_same(values: Sequence[Decimal], expected: Sequence[Decimal]) -> bool:
    return all(same(value, other) for value, other in zip(values, expected, strict=True))
