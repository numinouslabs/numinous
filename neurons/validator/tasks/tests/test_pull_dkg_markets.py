import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from freezegun import freeze_time

from neurons.validator.db.client import DatabaseClient
from neurons.validator.db.dkg_operations import DKG_HISTORY, DkgDatabaseOperations
from neurons.validator.models.dkg_client import (
    ExecutedTrade,
    ExecutedTradesPage,
    MarketResult,
    MarketResultsPage,
    MinerPayout,
    OpenedMarket,
    OpenedMarketsPage,
)
from neurons.validator.numinous_client.dkg_client import DkgClient
from neurons.validator.tasks.pull_dkg_markets import PullDkgMarkets
from neurons.validator.utils.logger.logger import NuminousLogger

MINER = "5MinerHotkey"
NOW = datetime(2026, 12, 21, 8, 0, tzinfo=timezone.utc)
HISTORY_START = NOW - DKG_HISTORY
OPENS = datetime(2026, 12, 20, tzinfo=timezone.utc)
REPORTED = datetime(2026, 12, 20, 15, 15, 9, 468778, tzinfo=timezone.utc)
ENDED = datetime(2026, 12, 20, 15, 15, 28, 632025, tzinfo=timezone.utc)
EXACT = Decimal("0.1234567890123456789012345678901234567891")


def make_market(market_id: str, opens_at: datetime = OPENS) -> OpenedMarket:
    return OpenedMarket(
        id=market_id,
        head_id="entity-israel",
        relation="AIR_STRIKES",
        tail_id="entity-lebanon",
        place_id=None,
        opens_at=opens_at,
        ends_at=opens_at + timedelta(days=30),
        opening_price=[EXACT] * 31,
        liquidity=Decimal("0.2526853804293323226927695407012241484532"),
        subsidy_units=2_000_000_000,
        vault_address="0xvault",
    )


def make_trade(number: int, market_id: str, shares: list[str] | None) -> ExecutedTrade:
    return ExecutedTrade(
        number=number,
        market_id=market_id,
        miner_uid=7,
        miner_hotkey=MINER,
        shares=shares,
        price=[EXACT] * 31,
        price_version=number,
        valid_until=OPENS + timedelta(days=2),
        limit_units=10_000_000_000,
        signature="ab" * 64,
        executed_at=OPENS + timedelta(hours=number),
    )


def make_result(market_id: str, decided_at: datetime = ENDED, version: int = 1) -> MarketResult:
    return MarketResult(
        market_id=market_id,
        version=version,
        outcome=1,
        reported_at=REPORTED,
        decided_at=decided_at,
        payouts=[MinerPayout(miner_uid=7, miner_hotkey=MINER, payout_units=1_703_363_267)],
    )


class TestPullDkgMarkets:
    @pytest.fixture(autouse=True)
    def frozen_now(self):
        with freeze_time(NOW):
            yield

    @pytest.fixture
    def dkg_operations(self, db_client: DatabaseClient) -> DkgDatabaseOperations:
        return DkgDatabaseOperations(db_client=db_client)

    @pytest.fixture
    def dkg_client(self) -> AsyncMock:
        dkg_client = AsyncMock(spec=DkgClient)
        dkg_client.get_opened_markets.return_value = OpenedMarketsPage(markets=[], next_offset=None)
        dkg_client.get_trades.return_value = ExecutedTradesPage(trades=[], next_after=None)
        dkg_client.get_market_results.return_value = MarketResultsPage(results=[], next_offset=None)
        return dkg_client

    @pytest.fixture
    def logger(self) -> MagicMock:
        return MagicMock(spec=NuminousLogger)

    @pytest.fixture
    def task(
        self, dkg_operations: DkgDatabaseOperations, dkg_client: AsyncMock, logger: MagicMock
    ) -> PullDkgMarkets:
        return PullDkgMarkets(
            interval_seconds=600.0,
            dkg_operations=dkg_operations,
            dkg_client=dkg_client,
            logger=logger,
        )

    @pytest.mark.parametrize(
        "changed, error",
        [
            ({"interval_seconds": 600}, ValueError),
            ({"interval_seconds": 0.0}, ValueError),
            ({"dkg_operations": "not operations"}, TypeError),
            ({"dkg_client": "not a client"}, TypeError),
            ({"logger": "not a logger"}, TypeError),
        ],
    )
    def test_init_rejects_bad_arguments(
        self,
        dkg_operations: DkgDatabaseOperations,
        dkg_client: AsyncMock,
        logger: MagicMock,
        changed: dict,
        error: type[Exception],
    ):
        arguments = {
            "interval_seconds": 600.0,
            "dkg_operations": dkg_operations,
            "dkg_client": dkg_client,
            "logger": logger,
        }

        with pytest.raises(error):
            PullDkgMarkets(**(arguments | changed))

    def test_name_and_interval(self, task: PullDkgMarkets):
        assert task.name == "pull-dkg-markets"
        assert task.interval_seconds == 600.0

    async def test_first_run_asks_everything_from_the_start(
        self, task: PullDkgMarkets, dkg_client: AsyncMock, logger: MagicMock
    ):
        await task.run()

        dkg_client.get_opened_markets.assert_awaited_once_with(HISTORY_START, 0)
        dkg_client.get_trades.assert_awaited_once_with(0)
        dkg_client.get_market_results.assert_awaited_once_with(HISTORY_START, 0)
        logger.info.assert_called_once_with(
            "DKG markets pulled", extra={"markets": 0, "trades": 0, "results": 0}
        )

    async def test_stores_markets_trades_and_results_with_their_exact_digits(
        self, task: PullDkgMarkets, dkg_client: AsyncMock, db_client: DatabaseClient
    ):
        dkg_client.get_opened_markets.return_value = OpenedMarketsPage(
            markets=[make_market("market-1"), make_market("market-2")], next_offset=None
        )
        dkg_client.get_trades.return_value = ExecutedTradesPage(
            trades=[make_trade(1, "market-1", ["3"] + ["1"] * 30), make_trade(2, "market-1", None)],
            next_after=None,
        )
        dkg_client.get_market_results.return_value = MarketResultsPage(
            results=[make_result("market-1")], next_offset=None
        )

        await task.run()

        markets = await db_client.many(
            """
                SELECT market_id, opening_price, liquidity, outcome, reported_at, result_decided_at
                FROM dkg_markets ORDER BY market_id
            """
        )
        assert [Decimal(chance) for chance in json.loads(markets[0][1])] == [EXACT] * 31
        assert markets[0][2:] == (
            "0.2526853804293323226927695407012241484532",
            1,
            REPORTED.isoformat(),
            ENDED.isoformat(),
        )
        assert markets[1][3:] == (None, None, None)
        trades = await db_client.many(
            "SELECT number, shares, price FROM dkg_market_trades ORDER BY number"
        )
        assert [trade[0] for trade in trades] == [1, 2]
        assert (json.loads(trades[0][1]), trades[1][1]) == (["3"] + ["1"] * 30, None)
        assert [Decimal(chance) for chance in json.loads(trades[0][2])] == [EXACT] * 31
        assert await db_client.many(
            "SELECT market_id, miner_uid, miner_hotkey, payout_units FROM dkg_market_payouts"
        ) == [("market-1", 7, MINER, 1_703_363_267)]

    async def test_next_run_asks_from_the_last_of_each_it_holds(
        self, task: PullDkgMarkets, dkg_client: AsyncMock
    ):
        dkg_client.get_opened_markets.return_value = OpenedMarketsPage(
            markets=[make_market("market-1")], next_offset=None
        )
        dkg_client.get_trades.return_value = ExecutedTradesPage(
            trades=[make_trade(4, "market-1", None)], next_after=None
        )
        dkg_client.get_market_results.return_value = MarketResultsPage(
            results=[make_result("market-1")], next_offset=None
        )
        await task.run()

        await task.run()

        assert dkg_client.get_opened_markets.await_args_list[-1] == call(OPENS, 0)
        assert dkg_client.get_trades.await_args_list[-1] == call(4)
        assert dkg_client.get_market_results.await_args_list[-1] == call(ENDED, 0)

    async def test_walks_every_page(
        self, task: PullDkgMarkets, dkg_client: AsyncMock, db_client: DatabaseClient
    ):
        dkg_client.get_opened_markets.side_effect = [
            OpenedMarketsPage(markets=[make_market("market-1")], next_offset=100),
            OpenedMarketsPage(markets=[make_market("market-2")], next_offset=None),
        ]
        dkg_client.get_trades.side_effect = [
            ExecutedTradesPage(trades=[make_trade(1, "market-1", None)], next_after=1),
            ExecutedTradesPage(trades=[make_trade(2, "market-2", None)], next_after=None),
        ]
        dkg_client.get_market_results.side_effect = [
            MarketResultsPage(results=[make_result("market-1")], next_offset=100),
            MarketResultsPage(results=[make_result("market-2")], next_offset=None),
        ]

        await task.run()

        assert dkg_client.get_opened_markets.await_args_list == [
            call(HISTORY_START, 0),
            call(HISTORY_START, 100),
        ]
        assert dkg_client.get_trades.await_args_list == [call(0), call(1)]
        assert dkg_client.get_market_results.await_args_list == [
            call(HISTORY_START, 0),
            call(HISTORY_START, 100),
        ]
        assert (await db_client.one("SELECT COUNT(*) FROM dkg_market_trades"))[0] == 2
        assert (await db_client.one("SELECT COUNT(*) FROM dkg_market_payouts"))[0] == 2

    async def test_a_corrected_result_is_followed_and_replaces_what_was_held(
        self, task: PullDkgMarkets, dkg_client: AsyncMock, db_client: DatabaseClient
    ):
        dkg_client.get_opened_markets.return_value = OpenedMarketsPage(
            markets=[make_market("market-1"), make_market("market-2")], next_offset=None
        )
        dkg_client.get_market_results.return_value = MarketResultsPage(
            results=[make_result("market-1"), make_result("market-2")], next_offset=None
        )
        await task.run()
        later = ENDED + timedelta(hours=4)
        corrected = make_result("market-1", later, version=2)
        corrected.payouts = [MinerPayout(miner_uid=8, miner_hotkey="5Other", payout_units=5)]
        reopened = MarketResult(
            market_id="market-2",
            version=2,
            outcome=None,
            reported_at=None,
            decided_at=later + timedelta(minutes=1),
            payouts=[],
        )
        dkg_client.get_market_results.return_value = MarketResultsPage(
            results=[corrected, reopened], next_offset=None
        )

        await task.run()
        await task.run()

        assert dkg_client.get_market_results.await_args_list[1] == call(ENDED, 0)
        assert dkg_client.get_market_results.await_args_list[2] == call(
            later + timedelta(minutes=1), 0
        )
        assert await db_client.many(
            "SELECT market_id, outcome, result_version FROM dkg_markets ORDER BY market_id"
        ) == [("market-1", 1, 2), ("market-2", None, 2)]
        assert await db_client.many(
            "SELECT market_id, miner_uid, payout_units FROM dkg_market_payouts"
        ) == [("market-1", 8, 5)]

    async def test_a_result_of_a_market_not_held_yet_waits_for_a_later_run(
        self, task: PullDkgMarkets, dkg_client: AsyncMock, db_client: DatabaseClient
    ):
        dkg_client.get_market_results.return_value = MarketResultsPage(
            results=[make_result("market-1")], next_offset=None
        )

        await task.run()
        dkg_client.get_opened_markets.return_value = OpenedMarketsPage(
            markets=[make_market("market-1")], next_offset=None
        )
        await task.run()

        assert dkg_client.get_market_results.await_args_list[-1] == call(HISTORY_START, 0)
        assert await db_client.many("SELECT market_id, outcome FROM dkg_markets") == [
            ("market-1", 1)
        ]
        assert (await db_client.one("SELECT COUNT(*) FROM dkg_market_payouts"))[0] == 1
