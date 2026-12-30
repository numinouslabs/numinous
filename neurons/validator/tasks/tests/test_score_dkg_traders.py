from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from freezegun import freeze_time

from neurons.validator.db.client import DatabaseClient
from neurons.validator.db.dkg_operations import DkgDatabaseOperations
from neurons.validator.models.dkg import DkgMarketModel, DkgMarketPayoutModel, DkgMarketResultModel
from neurons.validator.tasks.score_dkg_miners import SCORE_WINDOW
from neurons.validator.tasks.score_dkg_traders import ScoreDkgTraders
from neurons.validator.utils.logger.logger import NuminousLogger
from neurons.validator.utils.trading.replay import (
    payouts_of_result,
    profits_while_running,
    replay_trades,
)
from neurons.validator.utils.trading.tests.test_replay import (
    ALICE,
    ALICE_MINER,
    AN_HOUR,
    BOB,
    BOB_MINER,
    LATE,
    MARKET,
    MARKET_ID,
    OPENS,
    OTHER_VAULT,
    SOON,
    VAULT,
    Book,
)

A_DAY = timedelta(days=1)
REPORTED = OPENS + 3 * A_DAY
DECIDED = REPORTED + 9 * AN_HOUR
MOMENT = OPENS + 5 * A_DAY
ON_ANOTHER_VAULT = MARKET.model_copy(
    update={
        "market_id": "6a1d2b63-0b4f-4b62-9a1f-3c8e7d2f0b21",
        "vault_address": OTHER_VAULT.address,
    }
)


def result(
    version: int = 1,
    decided_at: datetime = DECIDED,
    outcome: int | None = 3,
    reported_at: datetime | None = REPORTED,
) -> DkgMarketResultModel:
    return DkgMarketResultModel(
        market_id=MARKET_ID,
        version=version,
        outcome=outcome,
        reported_at=reported_at,
        decided_at=decided_at,
    )


@pytest.fixture
def book() -> Book:
    book = Book()
    book.trade(ALICE, SOON)
    book.trade(BOB, LATE, OPENS + 2 * A_DAY)
    return book


def payouts_of(book: Book, reported_at: datetime | None = REPORTED) -> list[DkgMarketPayoutModel]:
    replayed = replay_trades(MARKET, book.trades, VAULT.chain_id)
    return [
        DkgMarketPayoutModel(
            market_id=MARKET_ID, miner_uid=uid, miner_hotkey=hotkey, payout_units=units
        )
        for (uid, hotkey), units in payouts_of_result(MARKET, replayed, reported_at).items()
    ]


class TestScoreDkgTraders:
    @pytest.fixture
    def dkg_operations(self, db_client: DatabaseClient) -> DkgDatabaseOperations:
        return DkgDatabaseOperations(db_client=db_client)

    @pytest.fixture
    def logger(self) -> MagicMock:
        return MagicMock(spec=NuminousLogger)

    @pytest.fixture
    def task(self, dkg_operations: DkgDatabaseOperations, logger: MagicMock) -> ScoreDkgTraders:
        return ScoreDkgTraders(300.0, dkg_operations, logger, VAULT.chain_id)

    @pytest.fixture
    async def held(self, dkg_operations: DkgDatabaseOperations, book: Book) -> None:
        await dkg_operations.save_markets([MARKET])
        await dkg_operations.save_trades(book.trades)

    async def _profits(self, db_client: DatabaseClient, moment: datetime = MOMENT) -> dict:
        rows = await db_client.many(
            "SELECT miner_uid, miner_hotkey, profit_units FROM dkg_trader_profits WHERE scored_at = ?",
            [moment.isoformat().replace("+00:00", "Z")],
        )
        return {(uid, hotkey): units for uid, hotkey, units in rows}

    @pytest.mark.parametrize(
        "changed, error",
        [
            ({"interval_seconds": 300}, ValueError),
            ({"dkg_operations": "not operations"}, TypeError),
            ({"logger": "not a logger"}, TypeError),
            ({"chain_id": "945"}, TypeError),
        ],
    )
    def test_init_rejects_bad_arguments(self, dkg_operations, logger, changed, error):
        arguments = {
            "interval_seconds": 300.0,
            "dkg_operations": dkg_operations,
            "logger": logger,
            "chain_id": VAULT.chain_id,
        }

        with pytest.raises(error):
            ScoreDkgTraders(**(arguments | changed))

    def test_name_and_interval(self, task: ScoreDkgTraders):
        assert (task.name, task.interval_seconds) == ("score-dkg-traders", 300.0)

    async def test_an_ended_market_counts_with_its_payouts_and_is_replayed_once(
        self, task, held, book, dkg_operations, db_client, logger
    ):
        payouts = payouts_of(book)
        await dkg_operations.save_market_results([result()], payouts)

        await task.score(MOMENT)

        assert await self._profits(db_client) == {
            (payout.miner_uid, payout.miner_hotkey): payout.payout_units for payout in payouts
        }
        assert await dkg_operations.get_ended_markets_to_replay(OPENS, MOMENT) == []
        await task.score(MOMENT + A_DAY)
        assert await self._profits(db_client, MOMENT + A_DAY) == await self._profits(db_client)
        assert logger.info.call_args.kwargs["extra"]["ended_markets_replayed"] == 0
        logger.error.assert_not_called()

    async def test_a_running_market_counts_with_what_its_positions_are_worth_so_far(
        self, task, held, book, db_client
    ):
        await task.score(MOMENT)

        replayed = replay_trades(MARKET, book.trades, VAULT.chain_id)
        assert await self._profits(db_client) == profits_while_running(MARKET, replayed, MOMENT)

    async def test_only_what_was_known_at_the_moment_counts(
        self, task, held, book, dkg_operations, db_client
    ):
        await dkg_operations.save_market_results(
            [result(decided_at=MOMENT + AN_HOUR)], payouts_of(book)
        )
        before_bob = OPENS + A_DAY

        await task.score(before_bob)

        first = replay_trades(MARKET, book.trades[:1], VAULT.chain_id)
        assert await self._profits(db_client, before_bob) == profits_while_running(
            MARKET, first, before_bob
        )

    async def test_a_market_whose_payouts_are_not_the_ones_replayed_does_not_count(
        self, task, held, book, dkg_operations, db_client, logger
    ):
        payouts = payouts_of(book)
        payouts[0].payout_units += 1
        await dkg_operations.save_market_results([result()], payouts)

        await task.score(MOMENT)

        assert await self._profits(db_client) == {}
        assert logger.error.call_args.kwargs["extra"] == {
            "market_id": MARKET_ID,
            "reason": "result 1: its payouts are not the ones the trades give",
        }
        assert logger.info.call_args.kwargs["extra"]["markets_that_failed_the_replay"] == 1

    async def test_a_market_that_cannot_be_read_does_not_hold_the_others(
        self, task, held, book, dkg_operations, db_client, logger
    ):
        broken: DkgMarketModel = MARKET.model_copy(
            update={"market_id": "not-a-uuid", "opening_price": "[]"}
        )
        trade = book.trades[0].model_copy(update={"market_id": "not-a-uuid", "number": 900})
        await dkg_operations.save_markets([broken])
        await dkg_operations.save_trades([trade])

        await task.score(MOMENT)

        assert set(await self._profits(db_client)) == {ALICE_MINER, BOB_MINER}
        logger.error.assert_called_once()

    async def test_a_corrected_result_is_replayed_again_and_a_reopened_market_runs(
        self, task, held, book, dkg_operations, db_client
    ):
        await dkg_operations.save_market_results([result()], payouts_of(book))
        await task.score(MOMENT)
        earlier = OPENS + 4 * AN_HOUR
        corrected = result(2, DECIDED + AN_HOUR, 1, earlier)
        await dkg_operations.save_market_results([corrected], payouts_of(book, earlier))

        await task.score(MOMENT + AN_HOUR)

        after = await self._profits(db_client, MOMENT + AN_HOUR)
        assert after[BOB_MINER] == 0
        assert after[ALICE_MINER] > 0

        reopened = result(3, DECIDED + 2 * AN_HOUR, None, None)
        await dkg_operations.save_market_results([reopened], [])
        await task.score(MOMENT + 2 * AN_HOUR)

        replayed = replay_trades(MARKET, book.trades, VAULT.chain_id)
        assert await self._profits(db_client, MOMENT + 2 * AN_HOUR) == profits_while_running(
            MARKET, replayed, MOMENT + 2 * AN_HOUR
        )

    async def test_a_market_ended_before_the_window_no_longer_counts(
        self, task, held, book, dkg_operations, db_client
    ):
        await dkg_operations.save_market_results([result()], payouts_of(book))

        await task.score(DECIDED + SCORE_WINDOW - AN_HOUR)
        await task.score(DECIDED + SCORE_WINDOW)

        assert await self._profits(db_client, DECIDED + SCORE_WINDOW - AN_HOUR) != {}
        assert await self._profits(db_client, DECIDED + SCORE_WINDOW) == {}

    async def test_markets_of_two_vaults_count_each_with_its_own(
        self, task, held, book, dkg_operations, db_client, logger
    ):
        on_the_other = Book(ON_ANOTHER_VAULT, numbered_from=201)
        on_the_other.trade(ALICE, LATE)
        await dkg_operations.save_markets([ON_ANOTHER_VAULT])
        await dkg_operations.save_trades(on_the_other.trades)

        await task.score(MOMENT)

        first = profits_while_running(
            MARKET, replay_trades(MARKET, book.trades, VAULT.chain_id), MOMENT
        )
        second = profits_while_running(
            ON_ANOTHER_VAULT,
            replay_trades(ON_ANOTHER_VAULT, on_the_other.trades, VAULT.chain_id),
            MOMENT,
        )
        assert await self._profits(db_client) == {
            ALICE_MINER: first[ALICE_MINER] + second[ALICE_MINER],
            BOB_MINER: first[BOB_MINER],
        }
        logger.error.assert_not_called()

    async def test_trades_signed_for_another_vault_do_not_count(
        self, task, book, dkg_operations, db_client, logger
    ):
        moved = MARKET.model_copy(update={"vault_address": OTHER_VAULT.address})
        await dkg_operations.save_markets([moved])
        await dkg_operations.save_trades(book.trades)

        await task.score(MOMENT)

        assert await self._profits(db_client) == {}
        assert "did not sign" in logger.error.call_args.kwargs["extra"]["reason"]

    async def test_it_runs_once_a_day_and_only_after_a_pull(
        self, task, dkg_operations, db_client, logger
    ):
        moment = datetime(2026, 12, 6, 15, tzinfo=timezone.utc)

        async def times_scored() -> int:
            return (await db_client.one("SELECT COUNT(*) FROM dkg_trader_scorings"))[0]

        with freeze_time(moment + timedelta(minutes=5)):
            await task.run()
            await dkg_operations.record_market_pull(moment)
            await task.run()
            assert await times_scored() == 0

            await dkg_operations.record_market_pull(moment + timedelta(minutes=1))
            await task.run()
            await task.run()

        assert await times_scored() == 1
        assert await dkg_operations.get_last_trader_scoring() == moment

    async def test_the_weights_read_the_last_scoring_in_effect_even_if_nobody_traded(
        self, task, held, dkg_operations, db_client
    ):
        await task.score(MOMENT)
        await dkg_operations.save_trader_profits(MOMENT + A_DAY, [])

        in_effect = await dkg_operations.get_latest_trader_profits(MOMENT + AN_HOUR)
        the_next_day = await dkg_operations.get_latest_trader_profits(MOMENT + 2 * A_DAY)

        assert {
            (profit.miner_uid, profit.miner_hotkey): profit.profit_units for profit in in_effect
        } == await self._profits(db_client)
        assert the_next_day == []
        assert await dkg_operations.get_latest_trader_profits(MOMENT - A_DAY) == []

    async def test_old_profits_are_cleaned_up_and_the_last_pull_is_kept(
        self, task, held, dkg_operations, db_client
    ):
        await dkg_operations.record_market_pull(MOMENT)
        await dkg_operations.record_market_pull(MOMENT + AN_HOUR)
        await task.score(MOMENT)

        await dkg_operations.delete_expired(MOMENT + A_DAY, batch_size=100)

        for table, left in (
            ("dkg_trader_profits", 0),
            ("dkg_trader_scorings", 0),
            ("dkg_market_pulls", 1),
        ):
            assert (await db_client.one(f"SELECT COUNT(*) FROM {table}"))[0] == left
