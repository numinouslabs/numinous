from collections.abc import Sequence
from decimal import Decimal

from neurons.validator.utils.trading.precision import precise

LOWEST_CHANCE = Decimal("0.0001")


@precise
def proposed_price(
    shares: Sequence[Decimal], price: Sequence[Decimal], days_passed: int
) -> list[Decimal]:
    # a passed day keeps the chance it had until it is known whether the act was reported on it
    open_now = [
        position > days_passed and chance > 0 for position, chance in enumerate(price, start=1)
    ]
    left = 1 - sum(price[:days_passed], Decimal(0))
    left_after_lowest = 1 - LOWEST_CHANCE * sum(open_now)
    total = sum(
        (share for share, is_open in zip(shares, open_now, strict=True) if is_open),
        Decimal(0),
    )
    return [
        (left * (share / total * left_after_lowest + LOWEST_CHANCE) if is_open else chance)
        for share, chance, is_open in zip(shares, price, open_now, strict=True)
    ]


@precise
def without_day(price: Sequence[Decimal], day: int) -> list[Decimal]:
    left = 1 - price[day - 1]
    return [
        Decimal(0) if position == day else chance / left
        for position, chance in enumerate(price, start=1)
    ]


@precise
def opening_price(curve: Sequence[Decimal], days_open: int) -> list[Decimal]:
    not_by_the_end = sum(curve[days_open:], Decimal(0))
    days_closed = len(curve) - 1 - days_open
    shares = [*curve[:days_open], *[Decimal(0)] * days_closed, not_by_the_end]
    open_outcomes = [*[Decimal(1)] * days_open, *[Decimal(0)] * days_closed, Decimal(1)]
    return proposed_price(shares, open_outcomes, 0)
