import click

from neurons.miner.client import MinerClient
from neurons.miner.commands.common import emit, with_client


@click.command(name="schema")
@click.option(
    "--closed",
    is_flag=True,
    help="The schema of the answer to a closed question (one with a relation).",
)
@with_client
def schema_command(client: MinerClient, closed: bool) -> None:
    """Print the JSON Schema a forecast must follow.

    \b
    It is the exact shape the backend checks when it opens a sealed forecast:
    anything that does not match is stored as invalid.

    \b
    There are two schemas. Without a flag this prints the one of a forecast
    made of statements, as it always did. With --closed it prints the one of
    the answer to a closed question (a question with a "relation" in numi
    round), which is only the distribution.

    \b
    The relation types are in the first one, under "relations" of the
    "relation" field: the company relations, and each broad geopolitical
    relation with the narrower relations under it.

    \b
    Example:
      numi schema --env test --wallet my_wallet --hotkey my_hotkey
      numi schema --closed --env test --wallet my_wallet --hotkey my_hotkey
    """
    emit(client.get_closed_schema() if closed else client.get_schema())
