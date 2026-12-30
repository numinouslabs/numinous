import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

import click

from neurons.miner.client import MinerClient
from neurons.miner.commands.common import Alpha, ExitCode, emit, fail, with_client
from neurons.miner.commands.submit import RECEIPTS_FOLDER
from neurons.miner.trading import (
    PlannedTrade,
    in_alpha,
    payout_by_outcome,
    shown_price,
    written_alpha,
)

_market_option = click.option(
    "--market",
    "market_id",
    type=click.UUID,
    required=True,
    help="The market to trade (an id from numi markets).",
)
_max_loss_option = click.option(
    "--max-loss",
    "max_loss_units",
    type=Alpha(),
    help="The most alpha your position in this market may lose. Needed to send.",
)
_dry_run_option = click.option(
    "--dry-run", is_flag=True, help="Print what the trade would do and send nothing."
)


def _read_shares(shares_file: TextIO) -> list[str]:
    try:
        # the signature is over this exact text
        content = json.load(shares_file, parse_float=str, parse_int=str)
    except json.JSONDecodeError as error:
        fail(ExitCode.INVALID_FORECAST, f"not JSON: {error}")

    shares = content.get("distribution") if isinstance(content, dict) else None
    if not isinstance(shares, list) or not all(isinstance(share, str) for share in shares):
        fail(ExitCode.INVALID_FORECAST, 'expected {"distribution": [31 numbers]}')
    return shares


def _save(client: MinerClient, name: str, kept: dict[str, object]) -> Path:
    file = RECEIPTS_FOLDER / client.hotkey / "trades" / f"{name}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.touch(mode=0o600)
    file.write_text(json.dumps(kept, indent=2))
    return file


def _send_or_show(
    client: MinerClient, trade: PlannedTrade, max_loss_units: int | None, dry_run: bool
) -> None:
    shown = {
        "sent": False,
        "market_id": trade.market.id,
        "vault": trade.market.vault_address,
        "price": shown_price(trade.price),
        "payout_alpha": payout_by_outcome(trade.market, trade.position, datetime.now(timezone.utc)),
        "max_loss_alpha": in_alpha(trade.margin_units),
    }
    if dry_run:
        emit(shown)
        return
    if max_loss_units is None:
        raise click.UsageError(
            f"nothing was sent: this can lose up to {written_alpha(trade.margin_units)} alpha, and "
            "numi signs no loss you did not name. Run it again with --max-loss, or --dry-run to "
            "see it"
        )
    if trade.margin_units > max_loss_units:
        fail(
            ExitCode.ABOVE_THE_MAX_LOSS,
            f"nothing was sent: this can lose up to {written_alpha(trade.margin_units)} alpha",
        )

    order = client.sign_trade(trade)
    kept = {"market_id": trade.market.id, "vault": trade.market.vault_address, "order": order}
    signed_at = datetime.fromisoformat(order["valid_until"]).strftime("%Y%m%dT%H%M%S")
    name = f"{trade.market.id}-{signed_at}-{trade.margin_units}"
    _save(client, name, kept)
    sent = client.send_trade(trade, order)
    file = _save(client, name, kept | {"answer": sent.model_dump(mode="json")})
    client.check_trade_receipt(sent, trade, order["signature"])
    emit(
        shown
        | {
            "sent": True,
            "number": sent.number,
            "locked_alpha": in_alpha(sent.margin_units),
            "saved_to": str(file),
        }
    )


@click.command(name="trade")
@_market_option
@_max_loss_option
@_dry_run_option
@click.argument("shares_file", type=click.File("r"), default="-")
@with_client
def trade_command(
    client: MinerClient,
    market_id: uuid.UUID,
    max_loss_units: int | None,
    dry_run: bool,
    shares_file: TextIO,
) -> None:
    """Move the price of a market to the distribution you give.

    \b
    The file holds {"distribution": [...]}: 31 numbers, one per day since the
    market opened and the last for "not reported", the same as the answer to a
    closed question. They are read as shares of their total. Days that passed
    and days the market does not cover are ignored.

    \b
    The further you move the price, the more you can win and lose. --max-loss is
    the most alpha your position in this market may lose: the price moves towards
    your numbers only as far as that allows. "payout_alpha" is what your whole
    position pays for each outcome, and "max_loss_alpha" the worst of them. It is
    what you sign: the vault takes no more than the largest loss you ever signed
    in this market. It stays locked in the vault until the market ends.
    One trade per market per day. The signed order and its receipt are saved under
    ~/.numinous/receipts/<hotkey>/trades/.

    \b
    Examples:
      numi trade --market 1109dce5-5586-4102-9ec0-c98e46c3495c --dry-run shares.json
      numi trade --market 1109dce5-5586-4102-9ec0-c98e46c3495c --max-loss 0.5 shares.json
    """
    shares = _read_shares(shares_file)
    _send_or_show(
        client, client.plan_trade(str(market_id), shares, max_loss_units), max_loss_units, dry_run
    )


@click.command(name="exit")
@_market_option
@_max_loss_option
@_dry_run_option
@with_client
def exit_command(
    client: MinerClient, market_id: uuid.UUID, max_loss_units: int | None, dry_run: bool
) -> None:
    """Close your position in a market at the current price.

    \b
    After it, the position pays the same whichever of the days still open
    comes true. It counts as the trade of the day in that market, and what the
    position had locked stays locked until the market ends: the exit does not
    count when the act turns out to be reported before it.

    \b
    Example:
      numi exit --market 1109dce5-5586-4102-9ec0-c98e46c3495c --max-loss 0.01
    """
    _send_or_show(client, client.plan_exit(str(market_id)), max_loss_units, dry_run)
