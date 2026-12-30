import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from bittensor_wallet import Keypair

from neurons.miner.client import BACKENDS, MinerClient, ReceiptInvalid
from neurons.miner.commands.common import ExitCode
from neurons.miner.models import MarketResponse
from neurons.miner.tests.test_miner_commands import run
from neurons.miner.trading import (
    SharesNotValid,
    plan_exit,
    plan_trade,
    plan_trade_within,
    signed_order,
)
from neurons.validator.utils.trading.signing import Vault, trade_message
from neurons.validator.utils.trading.units import locked_units

MINER = Keypair.create_from_seed("0x" + "03" * 32)
SIGNER = Keypair.create_from_uri("//Signer")
VAULT = "0x054677B71b090750FC1C1968d78860D63a772FA7"
MARKET_ID = "630cb7f7-6f58-4dbc-9175-f22bf1d3caf4"
OPENS = datetime(2026, 12, 21, 15, tzinfo=timezone.utc)
ON_DAY_TWO = OPENS + timedelta(hours=26)
UNIFORM = [str(Decimal(1) / 31)] * 31
SOON = ["0", "9"] + ["1"] * 29
MARKET = {
    "id": MARKET_ID,
    "head": "Iran",
    "relation": "AUTHORISES_FORCE",
    "tail": "Iraq",
    "place": None,
    "opens_at": OPENS.isoformat(),
    "ends_at": (OPENS + timedelta(days=30)).isoformat(),
    "price": UNIFORM,
    "price_version": 4,
    "liquidity": "0.25",
    "vault_address": VAULT,
    "status": "open",
    "status_until": (OPENS + timedelta(days=30)).isoformat(),
    "disputable": True,
    "result_version": None,
    "outcome": None,
    "reported_at": None,
    "reason": None,
    "payout_units": None,
    "a_field_added_later": "kept",
}
DECIDED = MARKET | {
    "status": "resolved",
    "result_version": 2,
    "outcome": 2,
    "reported_at": (OPENS + timedelta(hours=25)).isoformat(),
    "reason": "the first report was of another act",
    "payout_units": -1_500_000_000,
}


class _Clock(datetime):
    @classmethod
    def now(cls, tz=None) -> datetime:
        return ON_DAY_TWO


class Backend:
    def __init__(self) -> None:
        self.positions: list[dict] = []
        self.market = MARKET
        self.asked: list[str] = []
        self.orders: list[tuple[str, dict]] = []
        self.refuses_with: tuple[int, str] | None = None
        self.signer = SIGNER

    def get(self, url: str, **_) -> httpx.Response:
        if "/positions" in url:
            return self._answer(200, {"positions": self.positions, "next_offset": None})
        self.asked.append(url)
        first = "offset=0" in url
        page = {"markets": [] if first else [self.market], "next_offset": 200 if first else None}
        return self._answer(200, page)

    def post(self, url: str, content: bytes, **_) -> httpx.Response:
        order = json.loads(content)
        self.orders.append((url.rsplit("/", 1)[1], order))
        if self.refuses_with:
            status, detail = self.refuses_with
            return self._answer(status, {"detail": detail})
        if url.endswith("/disputes"):
            received = {"market_id": MARKET_ID, "received_at": ON_DAY_TWO.isoformat()}
            return self._answer(201, received | {"result_version": order["result_version"]})
        message = f"{MINER.ss58_address}:{MARKET_ID}:13:5:{order['signature']}"
        receipt = {
            "miner_hotkey": MINER.ss58_address,
            "market_id": MARKET_ID,
            "number": 13,
            "price_version": 5,
            "trade_signature": order["signature"],
            "signer_hotkey": SIGNER.ss58_address,
            "signature": self.signer.sign(message.encode()).hex(),
        }
        sent = {"number": 13, "price_version": 5, "price": UNIFORM, "receipt": receipt}
        return self._answer(200, sent | {"margin_units": order["limit_units"]})

    def _answer(self, status: int, content: dict) -> httpx.Response:
        return httpx.Response(status, json=content)


@pytest.fixture
def backend(monkeypatch, tmp_path: Path) -> Backend:
    backend = Backend()
    monkeypatch.setattr(httpx, "get", backend.get)
    monkeypatch.setattr(httpx, "post", backend.post)
    signed_by = BACKENDS["test"]._replace(receipt_signer=SIGNER.ss58_address)
    monkeypatch.setitem(BACKENDS, "test", signed_by)
    monkeypatch.setattr("neurons.miner.commands.trade.RECEIPTS_FOLDER", tmp_path / "receipts")
    for module in ("client", "commands.markets", "commands.trade"):
        monkeypatch.setattr(f"neurons.miner.{module}.datetime", _Clock)
    return backend


def shares_file(shares: list[str]) -> str:
    return '{"distribution": [' + ", ".join(shares) + "]}"


def market() -> MarketResponse:
    return MarketResponse.model_validate(MARKET)


class TestPlan:
    def test_what_is_signed_is_the_most_the_position_can_lose(self):
        trade = plan_trade(market(), None, SOON, ON_DAY_TWO)

        assert trade.margin_units == locked_units(-min(trade.position))
        assert trade.price[0] == market().price[0]
        assert trade.position[0] == 0

    def test_a_trade_adds_to_the_position_held(self):
        held = [Decimal(-3)] * 31

        alone = plan_trade(market(), None, SOON, ON_DAY_TWO)
        added = plan_trade(market(), held, SOON, ON_DAY_TWO)

        assert added.margin_units == alone.margin_units + 3 * 10**9

    @pytest.mark.parametrize("held", [None, [Decimal("-0.05")] * 31])
    def test_a_maximum_loss_stops_the_price_on_its_way(self, held: list[Decimal] | None):
        whole = plan_trade(market(), held, SOON, ON_DAY_TWO)
        most = whole.margin_units * 2 // 3

        limited = plan_trade_within(market(), held, SOON, ON_DAY_TWO, most)

        assert most * 0.9999 < limited.margin_units <= most
        assert market().price[1] < limited.price[1] < whole.price[1]
        assert limited == plan_trade(market(), held, limited.shares, ON_DAY_TWO)

    def test_a_maximum_loss_that_is_not_reached_changes_nothing(self):
        whole = plan_trade(market(), None, SOON, ON_DAY_TWO)

        assert plan_trade_within(market(), None, SOON, ON_DAY_TWO, 10**12) == whole

    def test_a_position_that_can_already_lose_more_is_refused(self):
        held = [Decimal(-3)] * 31

        with pytest.raises(SharesNotValid, match="as little as that"):
            plan_trade_within(market(), held, SOON, ON_DAY_TWO, 10**9)

    def test_an_exit_pays_the_same_on_every_open_day(self):
        held = [Decimal(0), Decimal(1)] + [Decimal("-0.2")] * 29

        trade = plan_exit(market(), held, ON_DAY_TWO)

        assert trade.shares is None
        assert max(trade.position[1:]) - min(trade.position[1:]) < Decimal("1e-25")

    @pytest.mark.parametrize(
        "shares, problem",
        [
            (["1"] * 30, "expected 31"),
            (["one"] + ["1"] * 30, "must be a number"),
            (["-1"] + ["1"] * 30, "zero or more"),
            (["NaN"] + ["1"] * 30, "zero or more"),
            (["1"] + ["0"] * 30, "nothing to any day still open"),
        ],
    )
    def test_numbers_that_cannot_be_a_trade_are_refused(self, shares: list[str], problem: str):
        with pytest.raises(SharesNotValid, match=problem):
            plan_trade(market(), None, shares, ON_DAY_TWO)

    @pytest.mark.parametrize("shares", [SOON, None])
    def test_the_order_is_signed_for_the_vault_of_its_market(self, shares: list[str] | None):
        held = [Decimal(0), Decimal(1)] + [Decimal("-0.2")] * 29
        trade = (
            plan_trade(market(), None, shares, ON_DAY_TWO)
            if shares
            else plan_exit(market(), held, ON_DAY_TWO)
        )

        order = signed_order(trade, MINER, 945, ON_DAY_TWO)

        message = trade_message(
            Vault(945, VAULT),
            UUID(MARKET_ID),
            4,
            datetime.fromisoformat(order["valid_until"]),
            shares,
            order["limit_units"],
        )
        assert MINER.verify(message, bytes.fromhex(order["signature"]))
        assert ("shares" in order) == (shares is not None)


class TestTrade:
    def test_a_trade_is_sent_as_written_and_its_receipt_kept(
        self, backend: Backend, environment: dict[str, str]
    ):
        written = ["0", "0.90"] + ["1e-2"] * 29

        result = run(
            ["trade", "--market", MARKET_ID, "--max-loss", "1"], environment, shares_file(written)
        )

        printed = json.loads(result.output)
        ((step, order),) = backend.orders
        assert (result.exit_code, printed["sent"], step) == (ExitCode.OK, True, "trades")
        assert order["shares"] == written
        assert order["seen_version"] == 4
        assert round(printed["max_loss_alpha"] * 10**9) == order["limit_units"]
        saved = Path(printed["saved_to"])
        kept = json.loads(saved.read_text())
        assert (kept["order"], kept["answer"]["number"], kept["vault"]) == (order, 13, VAULT)
        assert saved.stat().st_mode & 0o777 == 0o600

    def test_the_maximum_loss_is_given_in_alpha(
        self, backend: Backend, environment: dict[str, str]
    ):
        result = run(
            ["trade", "--market", MARKET_ID, "--max-loss", "0.05"], environment, shares_file(SOON)
        )

        ((_, order),) = backend.orders
        assert result.exit_code == ExitCode.OK
        assert 49_990_000 < order["limit_units"] <= 50_000_000
        assert json.loads(result.output)["max_loss_alpha"] == order["limit_units"] / 10**9

    def test_a_dry_run_sends_nothing(self, backend: Backend, environment: dict[str, str]):
        result = run(["trade", "--market", MARKET_ID, "--dry-run"], environment, shares_file(SOON))

        assert (result.exit_code, json.loads(result.output)["sent"]) == (ExitCode.OK, False)
        assert backend.orders == []

    def test_an_exit_is_sent_without_numbers(self, backend: Backend, environment: dict[str, str]):
        payoff = ["0", "1"] + ["-0.2"] * 29
        backend.positions = [
            {"market_id": MARKET_ID, "payoff": payoff, "margin_units": 200_000_000}
        ]

        result = run(["exit", "--market", MARKET_ID, "--max-loss", "1"], environment)

        ((step, order),) = backend.orders
        assert (result.exit_code, step) == (ExitCode.OK, "exit")
        assert "shares" not in order

    @pytest.mark.parametrize(
        "arguments, stdin, code",
        [
            (["exit", "--market", MARKET_ID], None, ExitCode.NO_POSITION),
            (
                ["trade", "--market", "11111111-1111-4111-8111-111111111111"],
                shares_file(SOON),
                ExitCode.NOT_AN_OPEN_MARKET,
            ),
            (["trade", "--market", MARKET_ID], "[1, 2]", ExitCode.INVALID_FORECAST),
            (["trade", "--market", MARKET_ID], "not json", ExitCode.INVALID_FORECAST),
            (["trade", "--market", MARKET_ID], shares_file(["1"]), ExitCode.INVALID_FORECAST),
        ],
    )
    def test_what_cannot_be_sent_has_its_exit_code(
        self, backend: Backend, environment: dict[str, str], arguments, stdin, code
    ):
        result = run(arguments, environment, stdin)

        assert result.exit_code == code
        assert json.loads(result.output)["error"] == code.name.lower()
        assert backend.orders == []

    @pytest.mark.parametrize(
        "arguments, code",
        [
            (["trade", "--market", MARKET_ID], 2),
            (["exit", "--market", MARKET_ID], 2),
            (["exit", "--market", MARKET_ID, "--max-loss", "0.1"], ExitCode.ABOVE_THE_MAX_LOSS),
            (["exit", "--market", MARKET_ID, "--max-loss", "nan"], 2),
            (["exit", "--market", MARKET_ID, "--max-loss", "inf"], 2),
        ],
    )
    def test_no_loss_is_signed_that_the_miner_did_not_name(
        self, backend: Backend, environment: dict[str, str], arguments, code
    ):
        backend.positions = [{"market_id": MARKET_ID, "payoff": ["-50000"] * 31, "margin_units": 1}]

        result = run(arguments, environment, shares_file(SOON))

        assert (result.exit_code, backend.orders) == (code, [])

    def test_nothing_is_signed_for_a_vault_that_is_not_listed(
        self, backend: Backend, environment: dict[str, str], monkeypatch
    ):
        monkeypatch.setitem(MARKET, "vault_address", "0x" + "11" * 20)

        result = run(
            ["trade", "--market", MARKET_ID, "--max-loss", "1"], environment, shares_file(SOON)
        )

        assert (result.exit_code, backend.orders) == (ExitCode.UNKNOWN_VAULT, [])

    def test_a_trade_not_covered_names_the_vault_of_the_market(
        self, backend: Backend, environment: dict[str, str]
    ):
        backend.refuses_with = (409, "the balance in the vault does not cover the margin")

        result = run(
            ["trade", "--market", MARKET_ID, "--max-loss", "1"], environment, shares_file(SOON)
        )

        assert VAULT in json.loads(result.output)["message"]

    def test_a_refusal_of_the_backend_is_shown(self, backend: Backend, environment: dict[str, str]):
        backend.refuses_with = (409, "this market was already traded today")

        result = run(
            ["trade", "--market", MARKET_ID, "--max-loss", "1"], environment, shares_file(SOON)
        )

        assert result.exit_code == ExitCode.BACKEND_REJECTED
        assert "already traded today" in json.loads(result.output)["message"]

    def test_a_receipt_signed_by_someone_else_is_reported(self, backend: Backend):
        backend.signer = MINER
        client = MinerClient("test", MINER)

        trade = client.plan_trade(MARKET_ID, SOON, None)

        order = client.sign_trade(trade)
        sent = client.send_trade(trade, order)

        with pytest.raises(ReceiptInvalid, match="trade 13"):
            client.check_trade_receipt(sent, trade, order["signature"])


class TestLists:
    def test_the_markets_of_every_page_are_printed(
        self, backend: Backend, environment: dict[str, str]
    ):
        result = run(["markets"], environment)

        (printed,) = json.loads(result.output)["markets"]
        assert (printed["id"], printed["a_field_added_later"]) == (MARKET_ID, "kept")
        assert (printed["day"], printed["price"]) == (2, [0.032258] * 31)
        assert '"price": [0.032258, 0.032258' in result.output

    def test_positions_are_printed_in_alpha(self, backend: Backend, environment: dict[str, str]):
        backend.positions = [
            {"market_id": MARKET_ID, "payoff": ["-1.5"] * 31, "margin_units": 1_500_000_000}
        ]

        result = run(["positions"], environment)

        (printed,) = json.loads(result.output)["positions"]
        assert (printed["head"], printed["locked_alpha"]) == ("Iran", 1.5)
        assert list(printed["payout_alpha"]) == [f"day_{day}" for day in range(1, 31)] + [
            "not_reported"
        ]
        assert set(printed["payout_alpha"].values()) == {-1.5}

    def test_a_market_not_decided_has_no_result(
        self, backend: Backend, environment: dict[str, str]
    ):
        (printed,) = json.loads(run(["markets"], environment).output)["markets"]

        assert (printed["status"], printed["result"], printed["reason"]) == ("open", None, None)
        assert not any("status=" in url for url in backend.asked)

    def test_a_decided_market_says_its_result_and_what_the_miner_lost(
        self, backend: Backend, environment: dict[str, str]
    ):
        backend.market = DECIDED

        result = run(["markets", "--status", "resolved", "--status", "paid"], environment)

        (printed,) = json.loads(result.output)["markets"]
        assert printed["result"] == {
            "version": 2,
            "happened_on": "2026-12-22",
            "payout_alpha": -1.5,
        }
        assert printed["reason"] == "the first report was of another act"
        assert "payout_units" not in printed
        assert all(url.endswith("&status=resolved&status=paid") for url in backend.asked)

    def test_an_act_that_did_not_happen_has_no_day(
        self, backend: Backend, environment: dict[str, str]
    ):
        backend.market = DECIDED | {"outcome": 31, "reported_at": None, "payout_units": None}

        (printed,) = json.loads(run(["markets"], environment).output)["markets"]

        assert printed["result"] == {"version": 2, "happened_on": None, "payout_alpha": None}

    def test_a_market_that_is_not_open_is_not_traded(
        self, backend: Backend, environment: dict[str, str]
    ):
        backend.market = DECIDED

        result = run(
            ["trade", "--market", MARKET_ID, "--max-loss", "1"], environment, shares_file(SOON)
        )

        assert result.exit_code == ExitCode.NOT_AN_OPEN_MARKET
        assert "is resolved, not open" in result.output
        assert backend.orders == []


DISPUTE = ["dispute", "--market", MARKET_ID, "--result-version", "2", "--reason", "another act"]


class TestDispute:
    @pytest.mark.parametrize(
        "said, happened_on, link",
        [
            (["--did-not-happen"], None, None),
            (["--happened-on", "2026-12-24", "--link", "https://x.y"], "2026-12-24", "https://x.y"),
        ],
    )
    def test_a_dispute_is_sent_with_the_right_result(
        self, backend: Backend, environment: dict[str, str], said, happened_on, link
    ):
        result = run([*DISPUTE, *said], environment)

        assert result.exit_code == ExitCode.OK
        assert json.loads(result.output)["received"] is True
        assert backend.orders == [
            (
                "disputes",
                {
                    "result_version": 2,
                    "happened_on": happened_on,
                    "reason": "another act",
                    "link": link,
                },
            )
        ]

    @pytest.mark.parametrize(
        "said",
        [
            [],
            ["--did-not-happen", "--happened-on", "2026-12-24", "--link", "https://x.y"],
            ["--happened-on", "2026-12-24"],
            ["--happened-on", "yesterday", "--link", "https://x.y"],
        ],
    )
    def test_nothing_is_sent_without_one_right_result(
        self, backend: Backend, environment: dict[str, str], said
    ):
        assert run([*DISPUTE, *said], environment).exit_code == 2
        assert backend.orders == []

    def test_a_market_without_a_result_is_told_the_day_only(
        self, backend: Backend, environment: dict[str, str]
    ):
        early = ["dispute", "--market", MARKET_ID, "--reason", "missed"]
        day = ["--happened-on", "2026-12-24", "--link", "https://x.y"]

        assert run([*early, "--did-not-happen"], environment).exit_code == 2
        sent = run([*early, *day], environment)

        assert json.loads(sent.output)["result_version"] is None
        assert [order["result_version"] for _, order in backend.orders] == [None]

    def test_why_the_backend_refused_is_printed(
        self, backend: Backend, environment: dict[str, str]
    ):
        backend.refuses_with = (410, "the time to dispute this result is over")

        result = run([*DISPUTE, "--did-not-happen"], environment)

        assert result.exit_code == ExitCode.BACKEND_REJECTED
        assert "the time to dispute this result is over" in result.output
