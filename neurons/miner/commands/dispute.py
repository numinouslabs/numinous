import uuid
from datetime import datetime

import click

from neurons.miner.client import MinerClient
from neurons.miner.commands.common import emit, with_client


@click.command(name="dispute")
@click.option(
    "--market",
    "market_id",
    type=click.UUID,
    required=True,
    help="The market whose result is wrong (an id from numi markets).",
)
@click.option(
    "--result-version",
    type=click.IntRange(min=1),
    help='The result you read: "version" in numi markets. A corrected one is another version. '
    "Leave it out while the market has no result.",
)
@click.option(
    "--happened-on",
    type=click.DateTime(["%Y-%m-%d"]),
    help="The day the act happened, in UTC.",
)
@click.option("--did-not-happen", is_flag=True, help="The act did not happen.")
@click.option("--reason", required=True, help="Why, in 500 characters at most.")
@click.option("--link", help="Where it is reported. Needed with --happened-on.")
@with_client
def dispute_command(
    client: MinerClient,
    market_id: uuid.UUID,
    result_version: int | None,
    happened_on: datetime | None,
    did_not_happen: bool,
    reason: str,
    link: str | None,
) -> None:
    """Tell us that the result of a market is wrong, or that its act was already reported.

    \b
    Any registered miner can, whether it traded in the market or not.
      It has no result: the act was reported and the market goes on. Say the day,
                        without --result-version. Said again, it replaces the first.
      It has a result:  say the right one, once per result: the day the act
                        happened, or that it did not.
    numi markets shows whether a market is still "disputable".

    \b
    A dispute does not stop the payout by itself and gets no answer. When we
    correct a result, numi markets shows the new one and its "reason".

    \b
    Examples:
      numi dispute --market 1109dce5-5586-4102-9ec0-c98e46c3495c --result-version 1 \\
        --did-not-happen --reason "the article is about an attack of 2019"
      numi dispute --market 1109dce5-5586-4102-9ec0-c98e46c3495c --result-version 1 \\
        --happened-on 2026-12-24 --reason "it was reported that day" --link https://...
      numi dispute --market 1109dce5-5586-4102-9ec0-c98e46c3495c \\
        --happened-on 2026-12-24 --reason "it was reported that day" --link https://...
    """
    if (happened_on is None) != did_not_happen:
        raise click.UsageError("give either --happened-on or --did-not-happen")
    if happened_on and not link:
        raise click.UsageError("--happened-on needs a --link to where it is reported")
    if did_not_happen and result_version is None:
        raise click.UsageError("--did-not-happen needs the --result-version that is wrong")
    received = client.dispute(
        str(market_id),
        result_version,
        happened_on.date() if happened_on else None,
        reason,
        link,
    )
    emit({"received": True} | received.model_dump(mode="json"))
