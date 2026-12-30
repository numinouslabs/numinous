from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from typing import NamedTuple
from uuid import UUID

from bittensor_wallet import Keypair

from neurons.miner.models import MarketResponse
from neurons.validator.utils.common.distribution_scoring import NOT_WITHIN_HORIZON, days_passed
from neurons.validator.utils.trading.payoff import trade_payoff
from neurons.validator.utils.trading.position import exit_price, margin, with_trade
from neurons.validator.utils.trading.price import proposed_price
from neurons.validator.utils.trading.signing import Vault, trade_message
from neurons.validator.utils.trading.units import UNITS_PER_ALPHA, locked_units, result_units

VALID_FOR = timedelta(minutes=5)
SHARE_DECIMALS = 12
HALVINGS = 30


class SharesNotValid(Exception):
    pass


class UnknownVault(Exception):
    pass


class PlannedTrade(NamedTuple):
    market: MarketResponse
    shares: list[str] | None
    price: list[Decimal]
    position: list[Decimal]
    margin_units: int


def in_units(alpha: str) -> int:
    return int((Decimal(alpha) * UNITS_PER_ALPHA).to_integral_value(ROUND_DOWN))


def in_alpha(units: int) -> float:
    return units / UNITS_PER_ALPHA


def written_alpha(units: int) -> str:
    whole, part = divmod(units, UNITS_PER_ALPHA)
    return f"{whole}.{part:09d}".rstrip("0").rstrip(".")


def shown_price(price: Sequence[Decimal]) -> list[float]:
    return [round(float(chance), 6) for chance in price]


def payout_by_outcome(
    market: MarketResponse, position: Sequence[Decimal], moment: datetime
) -> dict[str, float]:
    passed = days_passed(market.opens_at, moment)
    return {
        "not_reported"
        if outcome == NOT_WITHIN_HORIZON
        else f"day_{outcome}": in_alpha(result_units(value))
        for outcome, (value, chance) in enumerate(zip(position, market.price, strict=True), 1)
        # a report found late can still fall on a day that passed
        if chance > 0 and (outcome > passed or value)
    }


def _numbers(shares: Sequence[str]) -> list[Decimal]:
    if len(shares) != NOT_WITHIN_HORIZON:
        raise SharesNotValid(f"expected {NOT_WITHIN_HORIZON} numbers, got {len(shares)}")

    try:
        numbers = [Decimal(share) for share in shares]
    except InvalidOperation:
        raise SharesNotValid("every entry must be a number") from None

    if not all(number.is_finite() and number >= 0 for number in numbers):
        raise SharesNotValid("every number must be zero or more")

    return numbers


def _planned(
    market: MarketResponse,
    held: Sequence[Decimal],
    shares: list[str] | None,
    price: list[Decimal],
) -> PlannedTrade:
    position = with_trade(held, trade_payoff(market.liquidity, market.price, price))
    return PlannedTrade(market, shares, price, position, locked_units(margin(position, price)))


def plan_trade(
    market: MarketResponse, held: Sequence[Decimal] | None, shares: list[str], moment: datetime
) -> PlannedTrade:
    passed = days_passed(market.opens_at, moment)
    numbers = _numbers(shares)
    open_now = zip(numbers[passed:], market.price[passed:], strict=True)
    if not any(number > 0 and chance > 0 for number, chance in open_now):
        raise SharesNotValid("the numbers give nothing to any day still open")

    price = proposed_price(numbers, market.price, passed)
    return _planned(market, held or [Decimal(0)] * NOT_WITHIN_HORIZON, shares, price)


def _part_of_the_way(
    market: MarketResponse, numbers: Sequence[Decimal], passed: int, part: Decimal
) -> list[str]:
    target = proposed_price(numbers, market.price, passed)
    return [
        format(round(now + part * (wanted - now), SHARE_DECIMALS), "f")
        for now, wanted in zip(market.price, target, strict=True)
    ]


def plan_trade_within(
    market: MarketResponse,
    held: Sequence[Decimal] | None,
    shares: list[str],
    moment: datetime,
    max_loss_units: int,
) -> PlannedTrade:
    whole = plan_trade(market, held, shares, moment)
    if whole.margin_units <= max_loss_units:
        return whole

    passed = days_passed(market.opens_at, moment)
    numbers = _numbers(shares)

    def moved(part: Decimal) -> PlannedTrade:
        return plan_trade(market, held, _part_of_the_way(market, numbers, passed, part), moment)

    within, above = Decimal(0), Decimal(1)
    if moved(within).margin_units > max_loss_units:
        raise SharesNotValid("no trade towards these numbers can lose as little as that")
    # once above the maximum the loss only grows, so halving works
    for _ in range(HALVINGS):
        middle = (within + above) / 2
        if moved(middle).margin_units <= max_loss_units:
            within = middle
        else:
            above = middle
    return moved(within)


def plan_exit(market: MarketResponse, held: Sequence[Decimal], moment: datetime) -> PlannedTrade:
    passed = days_passed(market.opens_at, moment)
    price = exit_price(market.liquidity, held, market.price, passed)
    return _planned(market, held, None, price)


def signed_order(
    trade: PlannedTrade, hotkey: Keypair, chain_id: int, moment: datetime
) -> dict[str, object]:
    valid_until = moment.replace(microsecond=0) + VALID_FOR
    message = trade_message(
        Vault(chain_id, trade.market.vault_address),
        UUID(trade.market.id),
        trade.market.price_version,
        valid_until,
        trade.shares,
        trade.margin_units,
    )
    order = {
        "seen_version": trade.market.price_version,
        "valid_until": valid_until.isoformat(),
        "limit_units": trade.margin_units,
        "signature": hotkey.sign(message).hex(),
    }
    return order | ({"shares": trade.shares} if trade.shares is not None else {})
