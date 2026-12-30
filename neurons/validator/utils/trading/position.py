from collections.abc import Sequence
from decimal import Decimal

from neurons.validator.utils.trading.precision import precise


@precise
def with_trade(position: Sequence[Decimal], payoff: Sequence[Decimal]) -> list[Decimal]:
    return [held + gained for held, gained in zip(position, payoff, strict=True)]


@precise
def margin(position: Sequence[Decimal], price: Sequence[Decimal]) -> Decimal:
    worst = min(value for value, chance in zip(position, price, strict=True) if chance)
    return max(-worst, Decimal(0))


def _weights(
    liquidity: Decimal,
    position: Sequence[Decimal],
    price: Sequence[Decimal],
    days_passed: int,
) -> list[Decimal]:
    return [
        chance * (-value / liquidity).exp() if day > days_passed else Decimal(0)
        for day, (value, chance) in enumerate(zip(position, price, strict=True), start=1)
    ]


# a passed day cannot be traded, so an exit evens out only the days still open
@precise
def exit_price(
    liquidity: Decimal,
    position: Sequence[Decimal],
    price: Sequence[Decimal],
    days_passed: int,
) -> list[Decimal]:
    weights = _weights(liquidity, position, price, days_passed)
    left = 1 - sum(price[:days_passed], Decimal(0))
    total = sum(weights, Decimal(0))
    return [
        chance if day <= days_passed else left * weight / total
        for day, (weight, chance) in enumerate(zip(weights, price, strict=True), start=1)
    ]


@precise
def exit_value(
    liquidity: Decimal,
    position: Sequence[Decimal],
    price: Sequence[Decimal],
    days_passed: int,
) -> Decimal:
    left = 1 - sum(price[:days_passed], Decimal(0))
    total = sum(_weights(liquidity, position, price, days_passed), Decimal(0))
    return liquidity * (left / total).ln()
