import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import pytest
from bittensor_wallet import Keypair

from neurons.validator.models.dkg import (
    DkgMarketModel,
    DkgMarketPayoutModel,
    DkgMarketResultModel,
    DkgMarketTradeModel,
)
from neurons.validator.utils.common.distribution_scoring import days_passed
from neurons.validator.utils.trading.payoff import trade_payoff
from neurons.validator.utils.trading.position import exit_price, with_trade
from neurons.validator.utils.trading.price import opening_price, proposed_price
from neurons.validator.utils.trading.replay import (
    ReplayMismatch,
    check_result,
    payouts_of_result,
    profits_while_running,
    replay_trades,
)
from neurons.validator.utils.trading.signing import Vault, trade_message
from neurons.validator.utils.trading.tests.helpers import OUTCOMES, UNIFORM
from neurons.validator.utils.trading.units import result_units

VAULT = Vault(945, "0xA58440fDcA1E9dA0830EDC2DD9856f9a5371aa11")
OTHER_VAULT = Vault(945, "0xb9e94BB8b882548fDE94D9936Ba1F9aB25709288")
MARKET_ID = "5f0c1a52-9a3e-4a51-8f0e-2b7d6c1e9a10"
OPENS = datetime(2026, 12, 1, 15, tzinfo=UTC)
A_DAY = timedelta(days=1)
AN_HOUR = timedelta(hours=1)
DAYS_OPEN = 20
LIQUIDITY = Decimal("0.5")
PLENTY = 10**12
ALICE, BOB = Keypair.create_from_uri("//Alice"), Keypair.create_from_uri("//Bob")
UID_OF = {ALICE.ss58_address: 7, BOB.ss58_address: 8}
ALICE_MINER, BOB_MINER = (7, ALICE.ss58_address), (8, BOB.ss58_address)
SOON = ["9"] + ["1"] * (OUTCOMES - 1)
LATE = ["1"] * (OUTCOMES - 1) + ["60"]

MARKET = DkgMarketModel(
    market_id=MARKET_ID,
    head_id="a",
    relation="MEETS",
    tail_id="b",
    place_id=None,
    opens_at=OPENS,
    ends_at=OPENS + DAYS_OPEN * A_DAY,
    opening_price=json.dumps([str(chance) for chance in opening_price(UNIFORM, DAYS_OPEN)]),
    liquidity=str(LIQUIDITY),
    subsidy_units=2 * 10**9,
    vault_address=VAULT.address,
)


class Book:
    def __init__(self, market: DkgMarketModel = MARKET, numbered_from: int = 101) -> None:
        self.market = market
        self.numbered_from = numbered_from
        self.price = [Decimal(chance) for chance in json.loads(MARKET.opening_price)]
        self.held = {ALICE.ss58_address: [Decimal(0)] * OUTCOMES}
        self.held[BOB.ss58_address] = [Decimal(0)] * OUTCOMES
        self.trades: list[DkgMarketTradeModel] = []

    def trade(
        self,
        miner: Keypair,
        shares: list[str] | None,
        at: datetime = OPENS + AN_HOUR,
        limit_units: int = PLENTY,
        uid: int | None = None,
    ) -> list[Decimal]:
        hotkey, version = miner.ss58_address, len(self.trades) + 1
        passed = days_passed(OPENS, at)
        after = (
            exit_price(LIQUIDITY, self.held[hotkey], self.price, passed)
            if shares is None
            else proposed_price([Decimal(share) for share in shares], self.price, passed)
        )
        payoff = trade_payoff(LIQUIDITY, self.price, after)
        until = at + AN_HOUR
        vault = Vault(VAULT.chain_id, self.market.vault_address)
        market_id = UUID(self.market.market_id)
        signed = trade_message(vault, market_id, version - 1, until, shares, limit_units)
        self.held[hotkey] = with_trade(self.held[hotkey], payoff)
        self.price = after
        self.trades.append(
            DkgMarketTradeModel(
                number=self.numbered_from + version - 1,
                market_id=self.market.market_id,
                miner_uid=uid or UID_OF[hotkey],
                miner_hotkey=hotkey,
                shares=json.dumps(shares) if shares else None,
                price=json.dumps([str(chance) for chance in after]),
                price_version=version,
                valid_until=until,
                limit_units=limit_units,
                signature=miner.sign(signed).hex(),
                executed_at=at,
            )
        )
        return payoff


def test_the_payouts_of_a_market_are_found_again_from_its_trades():
    book = Book()
    book.trade(ALICE, SOON)
    book.trade(BOB, LATE, OPENS + 2 * A_DAY)
    book.trade(ALICE, None, OPENS + 3 * A_DAY)

    replayed = replay_trades(MARKET, book.trades, VAULT.chain_id)
    payouts = payouts_of_result(MARKET, replayed, OPENS + 4 * A_DAY + AN_HOUR)

    assert payouts == {
        ALICE_MINER: result_units(book.held[ALICE.ss58_address][4]),
        BOB_MINER: result_units(book.held[BOB.ss58_address][4]),
    }
    assert payouts[BOB_MINER] < 0


@pytest.mark.parametrize("second", [LATE, None])
@pytest.mark.parametrize("report_day", [1, 4])
def test_a_hotkey_back_with_a_new_uid_goes_on_with_the_position_of_the_first(second, report_day):
    book = Book()
    first = book.trade(ALICE, SOON)
    # another miner got the uid it had
    book.trade(BOB, LATE, OPENS + A_DAY, uid=7)
    book.trade(ALICE, second, OPENS + 2 * A_DAY, uid=12)

    replayed = replay_trades(MARKET, book.trades, VAULT.chain_id)
    payouts = payouts_of_result(MARKET, replayed, OPENS + report_day * A_DAY + AN_HOUR)

    alice = book.held[ALICE.ss58_address] if report_day == 4 else first
    assert payouts == {
        ALICE_MINER: result_units(alice[report_day]),
        (7, BOB.ss58_address): result_units(book.held[BOB.ss58_address][report_day]),
    }
    assert profits_while_running(MARKET, replayed, OPENS + 3 * A_DAY).keys() == payouts.keys()


def test_a_trade_made_after_the_report_and_every_later_one_do_not_count():
    book = Book()
    first = book.trade(ALICE, SOON)
    book.trade(BOB, LATE, OPENS + 5 * AN_HOUR)
    # numbered later though its moment is before the report
    book.trade(ALICE, LATE, OPENS + 2 * AN_HOUR)

    replayed = replay_trades(MARKET, book.trades, VAULT.chain_id)
    payouts = payouts_of_result(MARKET, replayed, OPENS + 3 * AN_HOUR)

    assert payouts == {ALICE_MINER: result_units(first[0]), BOB_MINER: 0}


def test_a_report_on_a_day_the_market_never_priced_pays_not_by_the_end():
    book = Book()
    payoff = book.trade(ALICE, SOON)
    replayed = replay_trades(MARKET, book.trades, VAULT.chain_id)

    late = payouts_of_result(MARKET, replayed, OPENS + (DAYS_OPEN + 1) * A_DAY)

    assert late == payouts_of_result(MARKET, replayed, None)
    assert late == {ALICE_MINER: result_units(payoff[-1])}


@pytest.mark.parametrize(
    "changed, reason",
    [
        ({"shares": json.dumps(LATE)}, "did not sign"),
        ({"limit_units": PLENTY + 1}, "did not sign"),
        ({"miner_hotkey": BOB.ss58_address}, "did not sign"),
        ({"price": MARKET.opening_price}, "its price is not"),
        ({"price_version": 2}, "is missing"),
    ],
)
def test_a_trade_that_is_not_what_its_miner_signed_is_refused(changed, reason):
    book = Book()
    book.trade(ALICE, SOON)

    with pytest.raises(ReplayMismatch, match=f"trade 101: .*{reason}"):
        replay_trades(MARKET, [book.trades[0].model_copy(update=changed)], VAULT.chain_id)


def test_a_trade_signed_for_another_vault_is_refused():
    book = Book()
    book.trade(ALICE, SOON)

    with pytest.raises(ReplayMismatch, match="did not sign"):
        replay_trades(
            MARKET.model_copy(update={"vault_address": OTHER_VAULT.address}),
            book.trades,
            VAULT.chain_id,
        )


def test_a_trade_that_can_lose_more_than_its_miner_signed_is_refused():
    book = Book()
    book.trade(ALICE, SOON, limit_units=1)

    with pytest.raises(ReplayMismatch, match="above the signed limit"):
        replay_trades(MARKET, book.trades, VAULT.chain_id)


def test_a_result_with_another_payout_or_without_a_miner_is_refused():
    result = DkgMarketResultModel(
        market_id=MARKET_ID, version=2, outcome=1, reported_at=OPENS, decided_at=OPENS
    )
    served = [
        DkgMarketPayoutModel(
            market_id=MARKET_ID, miner_uid=uid, miner_hotkey=hotkey, payout_units=units
        )
        for (uid, hotkey), units in ((ALICE_MINER, 5), (BOB_MINER, -3))
    ]

    check_result({ALICE_MINER: 5, BOB_MINER: -3}, result, served)
    for mine in ({ALICE_MINER: 5, BOB_MINER: -2}, {ALICE_MINER: 5}):
        with pytest.raises(ReplayMismatch, match="result 2"):
            check_result(mine, result, served)


def test_the_profit_of_a_running_market_ends_at_its_result():
    book = Book()
    book.trade(ALICE, LATE)
    replayed = replay_trades(MARKET, book.trades, VAULT.chain_id)

    by_day = [
        profits_while_running(MARKET, replayed, OPENS + day * A_DAY)[ALICE_MINER]
        for day in range(1, DAYS_OPEN + 1)
    ]

    # against the opening chances a trade starts below zero: disagreeing with them is not a profit
    assert by_day[0] < 0 < by_day[-1]
    assert by_day == sorted(by_day)
    assert by_day[-1] == payouts_of_result(MARKET, replayed, None)[ALICE_MINER]


def test_the_trades_of_others_do_not_change_the_profit_of_a_miner():
    book = Book()
    book.trade(ALICE, LATE)
    alone = replay_trades(MARKET, book.trades, VAULT.chain_id)
    book.trade(BOB, SOON, OPENS + A_DAY)
    moved = replay_trades(MARKET, book.trades, VAULT.chain_id)
    moment = OPENS + 6 * A_DAY

    assert (
        profits_while_running(MARKET, moved, moment)[ALICE_MINER]
        == profits_while_running(MARKET, alone, moment)[ALICE_MINER]
    )
