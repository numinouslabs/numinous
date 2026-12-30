import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from itertools import takewhile
from typing import NamedTuple
from uuid import UUID

from bittensor_wallet import Keypair

from neurons.validator.models.dkg import (
    DkgMarketModel,
    DkgMarketPayoutModel,
    DkgMarketResultModel,
    DkgMarketTradeModel,
)
from neurons.validator.utils.common.distribution_scoring import (
    NOT_WITHIN_HORIZON,
    days_passed,
    outcome_day,
)
from neurons.validator.utils.trading.payoff import trade_payoff
from neurons.validator.utils.trading.position import exit_price, margin, with_trade
from neurons.validator.utils.trading.precision import precise
from neurons.validator.utils.trading.price import proposed_price
from neurons.validator.utils.trading.signing import Vault, trade_message
from neurons.validator.utils.trading.units import locked_units, result_units

Miner = tuple[int, str]

_NOTHING = [Decimal(0)] * NOT_WITHIN_HORIZON


class ReplayMismatch(Exception):
    pass


class ReplayedTrade(NamedTuple):
    miner: Miner
    executed_at: datetime
    payoff: list[Decimal]


def _chances(stored: str) -> list[Decimal]:
    return [Decimal(chance) for chance in json.loads(stored)]


def _check_signature(vault: Vault, trade: DkgMarketTradeModel) -> None:
    signed = trade_message(
        vault,
        UUID(trade.market_id),
        trade.price_version - 1,
        trade.valid_until,
        json.loads(trade.shares) if trade.shares is not None else None,
        trade.limit_units,
    )
    if not Keypair(ss58_address=trade.miner_hotkey).verify(signed, bytes.fromhex(trade.signature)):
        raise ReplayMismatch(
            f"trade {trade.number}: the miner did not sign it for the vault of its market"
        )


def _price_after(
    trade: DkgMarketTradeModel,
    liquidity: Decimal,
    held: Sequence[Decimal],
    price: Sequence[Decimal],
    passed: int,
) -> list[Decimal]:
    if trade.shares is None:
        return exit_price(liquidity, held, price, passed)

    return proposed_price(_chances(trade.shares), price, passed)


def replay_trades(
    market: DkgMarketModel, trades: Sequence[DkgMarketTradeModel], chain_id: int
) -> list[ReplayedTrade]:
    vault = Vault(chain_id, market.vault_address)
    liquidity = Decimal(market.liquidity)
    price = _chances(market.opening_price)
    positions: dict[Miner, list[Decimal]] = defaultdict(lambda: _NOTHING)
    opened_by: dict[str, Miner] = {}
    replayed = []

    for version, trade in enumerate(trades, start=1):
        if trade.price_version != version:
            raise ReplayMismatch(f"trade {trade.number}: the trade before it is missing")

        _check_signature(vault, trade)

        # the alpha is the hotkey's, so a new uid of it goes on with the same position, and its
        # profit stays with the uid that opened it
        miner = opened_by.setdefault(trade.miner_hotkey, (trade.miner_uid, trade.miner_hotkey))
        passed = days_passed(market.opens_at, trade.executed_at)
        after = _price_after(trade, liquidity, positions[miner], price, passed)
        if after != _chances(trade.price):
            raise ReplayMismatch(f"trade {trade.number}: its price is not the one its shares give")

        payoff = trade_payoff(liquidity, price, after)
        positions[miner] = with_trade(positions[miner], payoff)
        if locked_units(margin(positions[miner], after)) > trade.limit_units:
            raise ReplayMismatch(f"trade {trade.number}: its margin is above the signed limit")

        replayed.append(ReplayedTrade(miner, trade.executed_at, payoff))
        price = after

    return replayed


def _positions(trades: Sequence[ReplayedTrade]) -> dict[Miner, list[Decimal]]:
    positions: dict[Miner, list[Decimal]] = defaultdict(lambda: _NOTHING)
    for trade in trades:
        positions[trade.miner] = with_trade(positions[trade.miner], trade.payoff)

    return positions


def payouts_of_result(
    market: DkgMarketModel, trades: Sequence[ReplayedTrade], reported_at: datetime | None
) -> dict[Miner, int]:
    # the first trade made after the report voids every later one
    kept = list(
        takewhile(lambda trade: reported_at is None or trade.executed_at <= reported_at, trades)
    )
    day = outcome_day(market.opens_at, reported_at)
    # a day the market never priced counts as not reported
    outcome = day if _chances(market.opening_price)[day - 1] else NOT_WITHIN_HORIZON
    without_a_trade = {trade.miner: _NOTHING for trade in trades}

    return {
        miner: result_units(position[outcome - 1])
        for miner, position in (without_a_trade | _positions(kept)).items()
    }


def check_result(
    payouts: dict[Miner, int], result: DkgMarketResultModel, served: Sequence[DkgMarketPayoutModel]
) -> None:
    if payouts != {
        (payout.miner_uid, payout.miner_hotkey): payout.payout_units for payout in served
    }:
        raise ReplayMismatch(
            f"result {result.version}: its payouts are not the ones the trades give"
        )


@precise
def _worth(position: Sequence[Decimal], opening: Sequence[Decimal], passed: int) -> Decimal:
    still_possible = list(zip(position, opening, strict=True))[passed:]
    return sum((value * chance for value, chance in still_possible), Decimal(0)) / sum(
        chance for _, chance in still_possible
    )


# valued on the opening chances, given that no report came on the days that passed
def profits_while_running(
    market: DkgMarketModel, trades: Sequence[ReplayedTrade], moment: datetime
) -> dict[Miner, int]:
    opening = _chances(market.opening_price)
    passed = days_passed(market.opens_at, moment)

    return {
        miner: result_units(_worth(position, opening, passed))
        for miner, position in _positions(trades).items()
    }
