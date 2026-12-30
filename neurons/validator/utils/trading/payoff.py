from collections.abc import Sequence
from decimal import Decimal

from neurons.validator.utils.trading.precision import precise


@precise
def market_liquidity(subsidy: Decimal, opening: Sequence[Decimal]) -> Decimal:
    return subsidy / -min(opening).ln()


@precise
def trade_payoff(
    liquidity: Decimal, before: Sequence[Decimal], after: Sequence[Decimal]
) -> list[Decimal]:
    return [
        liquidity * (new / old).ln() if new else Decimal(0)
        for old, new in zip(before, after, strict=True)
    ]
