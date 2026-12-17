import uuid
from typing import TextIO

import click
from pydantic import JsonValue

from neurons.miner.client import MinerClient, forecast_errors
from neurons.miner.commands.common import emit, read_forecast, reject_forecast, with_client

STATEMENTS, CLOSED_ANSWER = "statements", "closed answer"


def _is_a_closed_answer(forecast: JsonValue) -> bool:
    return (
        isinstance(forecast, dict) and "distribution" in forecast and "statements" not in forecast
    )


def _checked_as(schema: dict[str, JsonValue]) -> str:
    return STATEMENTS if "statements" in schema["properties"] else CLOSED_ANSWER


@click.command(name="validate")
@click.option(
    "--question",
    "question_id",
    type=click.UUID,
    help="Also check the forecast is the kind this question takes (an id from numi round).",
)
@click.argument("forecast_file", type=click.File("r"), default="-")
@with_client
def validate_command(
    client: MinerClient, question_id: uuid.UUID | None, forecast_file: TextIO
) -> None:
    """Check a forecast against the schema the backend opens it with.

    \b
    The forecast is JSON, read from FORECAST_FILE, or from stdin when no file
    is given. Prints {"valid": true, "checked_as": ...}, or {"valid": false,
    "errors": [{"path", "message"}]} and exits 4.

    \b
    There are two kinds of forecast, and the one checked is the one the JSON
    is: with "statements" it is checked as statements, with only a
    "distribution" as the answer to a closed question. "checked_as" says
    which ("statements" or "closed answer"). No flag is needed.

    \b
    With --question the forecast is checked against the schema of that
    question of the open round instead, so statements written for a closed
    question, or only a distribution for any other question, are refused
    here as numi submit would refuse them. Exits 10 when the question is not
    in the open round.

    \b
    Each statement carries a "distribution" of 31 numbers from 0 to 1: the
    chance it first appears on day 1, 2, ... 30 after the deadline, then the
    chance it does not appear within 30 days. They are divided by their total,
    so they need not add up to 1, but at least one has to be above 0.

    \b
    A statement can carry an optional "place", the town or city where the act
    happens, e.g. {"head": "Israel", "relation": "ATTACKS", "tail": "Lebanon",
    "place": "Mansouri", "distribution": [...]}. When given, it has to match.

    \b
    A closed question (one with a "relation" in numi round) already names the
    act, so its answer is only the distribution, with an optional "rationale"
    and "sources": {"version": 3, "distribution": [...]}.

    \b
    Inline, no file:
      numi validate <<'EOF'
      {"version": 3, "statements": [{"head": "Apple", "relation": "INVESTS_IN",
       "tail": "TSMC", "distribution": [0.15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.85]}]}
      EOF

    \b
    The answer to a closed question, checked for that question:
      numi validate --question 7c0b3d52-6a1e-4f0d-9d0f-2b1f5c8e4a11 <<'EOF'
      {"version": 3, "distribution": [0.15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.85]}
      EOF

    \b
    From a file:
      numi validate forecast.json --env test --wallet my_wallet --hotkey my_hotkey
    """
    forecast = read_forecast(forecast_file)
    if question_id:
        schema = client.get_schema_of(str(question_id))
    elif _is_a_closed_answer(forecast):
        schema = client.get_closed_schema()
    else:
        schema = client.get_schema()
    errors = forecast_errors(forecast, schema)
    if errors:
        reject_forecast(errors)

    emit({"valid": True, "checked_as": _checked_as(schema)})
