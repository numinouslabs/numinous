import functools
import json
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from decimal import InvalidOperation
from enum import IntEnum
from pathlib import Path
from typing import NoReturn, TextIO

import click
import httpx
from bittensor.evm import EvmRpcError
from pydantic import JsonValue

from neurons.miner.client import (
    AlreadySubmitted,
    BackendRejected,
    DeadlinePassed,
    MinerClient,
    MinerEnv,
    NoPosition,
    NoRoundAccepting,
    NotAnOpenMarket,
    NotAQuestionOfTheRound,
    ReceiptInvalid,
)
from neurons.miner.models import ForecastError
from neurons.miner.trading import SharesNotValid, UnknownVault, in_units
from neurons.miner.vault import NotEnoughAlpha, Unconfirmed, VaultRefused
from neurons.miner.wallet import (
    DEFAULT_WALLET_PATH,
    ColdkeyNotFound,
    EvmKeyUnavailable,
    HotkeyNotFound,
    load_hotkey,
)


class Moment(click.ParamType):
    name = "datetime"

    def convert(
        self, value: str, parameter: click.Parameter | None, context: click.Context | None
    ) -> datetime:
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            self.fail(
                f"{value!r} is not an ISO 8601 date-time, e.g. 2026-10-13T17:00:00Z",
                parameter,
                context,
            )
        return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


class Alpha(click.ParamType):
    name = "alpha"

    def convert(
        self, value: str, parameter: click.Parameter | None, context: click.Context | None
    ) -> int:
        try:
            units = in_units(value)
        except (InvalidOperation, ValueError, OverflowError):
            self.fail(f"{value!r} is not an amount of alpha", parameter, context)
        if units <= 0:
            self.fail(f"{value!r} is not above a billionth of an alpha", parameter, context)
        return units


class ExitCode(IntEnum):
    OK = 0
    NO_ROUND_ACCEPTING = 3
    INVALID_FORECAST = 4
    BACKEND_REJECTED = 5
    BACKEND_UNREACHABLE = 6
    HOTKEY_NOT_FOUND = 7
    ALREADY_SUBMITTED = 8
    DEADLINE_PASSED = 9
    NOT_A_QUESTION_OF_THE_ROUND = 10
    RECEIPT_INVALID = 11
    NOT_AN_OPEN_MARKET = 12
    NO_POSITION = 13
    UNKNOWN_VAULT = 14
    ABOVE_THE_MAX_LOSS = 15
    VAULT_REFUSED = 16
    WALLET_UNAVAILABLE = 17
    NOT_ENOUGH_ALPHA = 18
    WITHDRAWAL_PENDING = 19
    NO_WITHDRAWAL = 20
    CHAIN_UNREACHABLE = 21
    UNCONFIRMED = 22


_FAILURES: dict[type[Exception], ExitCode] = {
    HotkeyNotFound: ExitCode.HOTKEY_NOT_FOUND,
    NoRoundAccepting: ExitCode.NO_ROUND_ACCEPTING,
    BackendRejected: ExitCode.BACKEND_REJECTED,
    AlreadySubmitted: ExitCode.ALREADY_SUBMITTED,
    DeadlinePassed: ExitCode.DEADLINE_PASSED,
    NotAQuestionOfTheRound: ExitCode.NOT_A_QUESTION_OF_THE_ROUND,
    ReceiptInvalid: ExitCode.RECEIPT_INVALID,
    NotAnOpenMarket: ExitCode.NOT_AN_OPEN_MARKET,
    NoPosition: ExitCode.NO_POSITION,
    SharesNotValid: ExitCode.INVALID_FORECAST,
    VaultRefused: ExitCode.VAULT_REFUSED,
    NotEnoughAlpha: ExitCode.NOT_ENOUGH_ALPHA,
    Unconfirmed: ExitCode.UNCONFIRMED,
    UnknownVault: ExitCode.UNKNOWN_VAULT,
    EvmKeyUnavailable: ExitCode.WALLET_UNAVAILABLE,
    ColdkeyNotFound: ExitCode.WALLET_UNAVAILABLE,
    EvmRpcError: ExitCode.CHAIN_UNREACHABLE,
    ConnectionError: ExitCode.CHAIN_UNREACHABLE,
    TimeoutError: ExitCode.CHAIN_UNREACHABLE,
}


def _formatted(value: JsonValue, indent: str = "") -> str:
    inner = indent + "  "
    if isinstance(value, dict) and value:
        fields = [f"{inner}{json.dumps(name)}: {_formatted(value[name], inner)}" for name in value]
        return "{\n" + ",\n".join(fields) + f"\n{indent}}}"
    if isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value):
        items = [inner + _formatted(item, inner) for item in value]
        return "[\n" + ",\n".join(items) + f"\n{indent}]"
    return json.dumps(value)


def emit(payload: JsonValue) -> None:
    click.echo(_formatted(payload))


def fail(code: ExitCode, message: str) -> NoReturn:
    emit({"error": code.name.lower(), "message": message})
    sys.exit(code)


def read_forecast(forecast_file: TextIO) -> JsonValue:
    try:
        return json.load(forecast_file)
    except json.JSONDecodeError as error:
        fail(ExitCode.INVALID_FORECAST, f"not JSON: {error}")


def reject_forecast(errors: list[ForecastError]) -> NoReturn:
    emit({"valid": False, "errors": [error.model_dump() for error in errors]})
    sys.exit(ExitCode.INVALID_FORECAST)


def wallet_options(command: Callable[..., None]) -> Callable[..., None]:
    @click.option(
        "--env",
        type=click.Choice(["test", "prod"]),
        envvar="NUMINOUS_ENV",
        default="prod",
        show_default=True,
        help="Backend to talk to. Env var NUMINOUS_ENV.",
    )
    @click.option(
        "--wallet",
        envvar="NUMINOUS_WALLET",
        required=True,
        help="Wallet name. Env var NUMINOUS_WALLET.",
    )
    @click.option(
        "--hotkey",
        envvar="NUMINOUS_HOTKEY",
        default="default",
        show_default=True,
        help="Hotkey name in the wallet. Env var NUMINOUS_HOTKEY.",
    )
    @click.option(
        "--wallet-path",
        envvar="NUMINOUS_WALLET_PATH",
        type=click.Path(file_okay=False, path_type=Path),
        default=DEFAULT_WALLET_PATH,
        show_default=True,
        help="Folder holding the wallets. Env var NUMINOUS_WALLET_PATH.",
    )
    @functools.wraps(command)
    def wrapper(**arguments) -> None:
        command(**arguments)

    return wrapper


def naming_failures(command: Callable[..., None]) -> Callable[..., None]:
    @functools.wraps(command)
    def wrapper(**arguments) -> None:
        try:
            command(**arguments)
        except httpx.HTTPError as error:
            fail(ExitCode.BACKEND_UNREACHABLE, f"{type(error).__name__}: {error}")
        except tuple(_FAILURES) as error:
            code = next(code for known, code in _FAILURES.items() if isinstance(error, known))
            fail(code, str(error))

    return wrapper


def with_client(command: Callable[..., None]) -> Callable[..., None]:
    @wallet_options
    @functools.wraps(command)
    @naming_failures
    def wrapper(env: MinerEnv, wallet: str, hotkey: str, wallet_path: Path, **arguments) -> None:
        command(MinerClient(env, load_hotkey(wallet, hotkey, wallet_path)), **arguments)

    return wrapper
