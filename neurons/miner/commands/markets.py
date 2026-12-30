from datetime import datetime, timezone

import click
from pydantic import JsonValue

from neurons.miner.client import MinerClient
from neurons.miner.commands.common import emit, with_client
from neurons.miner.models import MarketResponse, MarketStatus
from neurons.miner.trading import in_alpha, payout_by_outcome, shown_price
from neurons.validator.utils.common.distribution_scoring import days_passed


def _result(market: MarketResponse) -> dict[str, JsonValue] | None:
    if market.outcome is None:
        return None
    return {
        "version": market.result_version,
        "happened_on": market.reported_at.date().isoformat() if market.reported_at else None,
        "payout_alpha": None if market.payout_units is None else in_alpha(market.payout_units),
    }


def _shown(market: MarketResponse, moment: datetime) -> dict[str, JsonValue]:
    raw = {"result_version", "outcome", "reported_at", "payout_units"}
    return market.model_dump(mode="json", exclude=raw) | {
        "day": days_passed(market.opens_at, moment) + 1,
        "price": shown_price(market.price),
        "liquidity": round(float(market.liquidity), 6),
        "result": _result(market),
    }


@click.command(name="markets")
@click.option(
    "--status",
    "statuses",
    type=click.Choice([status.value for status in MarketStatus]),
    multiple=True,
    help="Only the markets in this status. Can be given more than once.",
)
@with_client
def markets_command(client: MinerClient, statuses: tuple[str, ...]) -> None:
    """Print the markets and where each one stands, as JSON, the soonest to end first.

    \b
    Each market is one closed question: head, relation, tail and, for some, a
    place. "price" holds the chance of each outcome now: one per day since
    opens_at (24 hours each) and the last one for "not reported". "day" is the
    day it is on: 2 is the second number. A day the market does not cover has a
    chance of 0.

    \b
    "status" is where it stands and "status_until" when that ends:
      opening      listed, not on the vault yet: it cannot be traded
      open         it can be traded
      paused       trading is stopped for now
      ended        its time is up and its result is not decided yet: when the act
                   was not reported, late news are waited for
      resolved     it has a result, which can still be corrected
      finalizing   the result cannot be disputed any more, and the vault pays it
      paid         finished
      voided       cancelled: nobody wins or loses

    \b
    "disputable" says whether numi dispute can be used: before there is a result,
    to say that the act already happened; after it, to say that it is wrong.

    \b
    "result" is there once it is decided: the day the act happened, or null when
    it did not, and what you won or lost. "reason" says why a result was corrected
    or a market reopened. Paid and voided markets are printed only with --status.

    \b
    Examples:
      numi markets --env test --wallet my_wallet --hotkey my_hotkey
      numi markets --status resolved
    """
    now = datetime.now(timezone.utc)
    emit(
        {
            "markets": [
                _shown(market, now)
                for market in client.get_markets([MarketStatus(status) for status in statuses])
            ]
        }
    )


@click.command(name="positions")
@with_client
def positions_command(client: MinerClient) -> None:
    """Print your positions in the open markets, as JSON.

    \b
    "payout_alpha" is what the position pays for each outcome still possible.
    "locked_alpha" is what it keeps locked in the vault until the market ends.

    \b
    Example:
      numi positions
    """
    now = datetime.now(timezone.utc)
    market_of = {market.id: market for market in client.get_markets()}
    emit(
        {
            "positions": [
                {
                    "market_id": market.id,
                    "head": market.head,
                    "relation": market.relation,
                    "tail": market.tail,
                    "payout_alpha": payout_by_outcome(market, position.payoff, now),
                    "locked_alpha": in_alpha(position.margin_units),
                }
                for position in client.get_positions()
                if (market := market_of.get(position.market_id))
            ]
        }
    )
