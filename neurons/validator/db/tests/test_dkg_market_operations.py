import json
from datetime import datetime, timedelta, timezone

import pytest

from neurons.validator.db.client import DatabaseClient
from neurons.validator.db.dkg_operations import DkgDatabaseOperations
from neurons.validator.models.dkg import (
    DkgMarketModel,
    DkgMarketPayoutModel,
    DkgMarketResultModel,
    DkgMarketTradeModel,
)

MINER = "5MinerHotkey"
OTHER_MINER = "5OtherMinerHotkey"
OPENS = datetime(2026, 12, 1, tzinfo=timezone.utc)
REPORTED = datetime(2026, 12, 8, 14, 30, tzinfo=timezone.utc)
ENDED = datetime(2026, 12, 9, 0, 15, tzinfo=timezone.utc)
EXACT = "0.1234567890123456789012345678901234567891"


def make_market(market_id: str, opens_at: datetime = OPENS) -> DkgMarketModel:
    return DkgMarketModel(
        market_id=market_id,
        head_id="entity-israel",
        relation="AIR_STRIKES",
        tail_id="entity-lebanon",
        place_id=None,
        opens_at=opens_at,
        ends_at=opens_at + timedelta(days=30),
        opening_price=json.dumps([EXACT] * 31),
        liquidity="29.12",
        subsidy_units=100_000_000_000,
        vault_address="0xvault",
    )


def make_trade(number: int, market_id: str, shares: list[str] | None) -> DkgMarketTradeModel:
    return DkgMarketTradeModel(
        number=number,
        market_id=market_id,
        miner_uid=7,
        miner_hotkey=MINER,
        shares=json.dumps(shares) if shares is not None else None,
        price=json.dumps([EXACT] * 31),
        price_version=number,
        valid_until=OPENS + timedelta(days=2),
        limit_units=2**63 - 1,
        signature="ab" * 64,
        executed_at=OPENS + timedelta(hours=number),
    )


def make_result(
    market_id: str,
    decided_at: datetime = ENDED,
    reported_at: datetime | None = REPORTED,
    version: int = 1,
    outcome: int | None = 8,
) -> DkgMarketResultModel:
    return DkgMarketResultModel(
        market_id=market_id,
        version=version,
        outcome=outcome,
        reported_at=reported_at,
        decided_at=decided_at,
    )


def make_payout(market_id: str, miner_hotkey: str, units: int) -> DkgMarketPayoutModel:
    return DkgMarketPayoutModel(
        market_id=market_id, miner_uid=7, miner_hotkey=miner_hotkey, payout_units=units
    )


async def count(db_client: DatabaseClient, table: str) -> int:
    return (await db_client.one(f"SELECT COUNT(*) FROM {table}"))[0]


class TestDkgMarketOperations:
    @pytest.fixture
    def dkg_operations(self, db_client: DatabaseClient) -> DkgDatabaseOperations:
        return DkgDatabaseOperations(db_client=db_client)

    async def test_a_market_is_kept_as_it_opened_with_its_exact_digits(
        self, dkg_operations: DkgDatabaseOperations, db_client: DatabaseClient
    ):
        await dkg_operations.save_markets([make_market("market-1")])
        await dkg_operations.save_markets([make_market("market-1")])

        [row] = await db_client.many(
            "SELECT opening_price, liquidity, subsidy_units, result_decided_at FROM dkg_markets"
        )
        assert json.loads(row[0]) == [EXACT] * 31
        assert row[1:] == ("29.12", 100_000_000_000, None)

    async def test_the_last_opening_is_where_the_next_pull_starts(
        self, dkg_operations: DkgDatabaseOperations
    ):
        assert await dkg_operations.get_last_market_opening() is None

        await dkg_operations.save_markets(
            [make_market("market-1"), make_market("market-2", OPENS + timedelta(days=1))]
        )

        assert await dkg_operations.get_last_market_opening() == OPENS + timedelta(days=1)

    async def test_trades_are_kept_once_and_an_exit_has_no_shares(
        self, dkg_operations: DkgDatabaseOperations, db_client: DatabaseClient
    ):
        assert await dkg_operations.get_last_trade_number() == 0
        trades = [make_trade(1, "market-1", ["3"] + ["1"] * 30), make_trade(2, "market-1", None)]

        await dkg_operations.save_trades(trades)
        await dkg_operations.save_trades(trades)

        rows = await db_client.many(
            "SELECT number, shares, limit_units FROM dkg_market_trades ORDER BY number"
        )
        assert [(row[0], row[2]) for row in rows] == [(1, 2**63 - 1), (2, 2**63 - 1)]
        assert (json.loads(rows[0][1])[0], rows[1][1]) == ("3", None)
        assert await dkg_operations.get_last_trade_number() == 2

    async def test_a_result_ends_its_market_and_keeps_every_payout(
        self, dkg_operations: DkgDatabaseOperations, db_client: DatabaseClient
    ):
        await dkg_operations.save_markets([make_market("market-1"), make_market("market-2")])
        assert await dkg_operations.get_last_result_decision() is None

        await dkg_operations.save_market_results(
            [make_result("market-1")],
            [
                make_payout("market-1", MINER, 1_500_000_000),
                make_payout("market-1", OTHER_MINER, -2_000_000_000),
            ],
        )

        markets = await db_client.many(
            """
                SELECT market_id, outcome, reported_at, result_version, result_decided_at
                FROM dkg_markets ORDER BY market_id
            """
        )
        assert markets[0] == ("market-1", 8, REPORTED.isoformat(), 1, ENDED.isoformat())
        assert markets[1] == ("market-2", None, None, None, None)
        payouts = await db_client.many(
            "SELECT miner_hotkey, payout_units FROM dkg_market_payouts ORDER BY miner_hotkey"
        )
        assert payouts == [(MINER, 1_500_000_000), (OTHER_MINER, -2_000_000_000)]
        assert await dkg_operations.get_last_result_decision() == ENDED

    async def test_a_result_served_again_overwrites_and_a_market_never_reported_has_no_report(
        self, dkg_operations: DkgDatabaseOperations, db_client: DatabaseClient
    ):
        await dkg_operations.save_markets([make_market("market-1")])
        result = make_result("market-1", reported_at=None)

        await dkg_operations.save_market_results([result], [make_payout("market-1", MINER, 5)])
        await dkg_operations.save_market_results([result], [make_payout("market-1", MINER, 7)])

        assert await db_client.many("SELECT reported_at FROM dkg_markets") == [(None,)]
        assert await db_client.many("SELECT payout_units FROM dkg_market_payouts") == [(7,)]

    async def test_a_corrected_result_replaces_the_payouts_and_a_reopened_market_has_none(
        self, dkg_operations: DkgDatabaseOperations, db_client: DatabaseClient
    ):
        await dkg_operations.save_markets([make_market("market-1")])
        await dkg_operations.save_market_results(
            [make_result("market-1")],
            [make_payout("market-1", MINER, 5), make_payout("market-1", OTHER_MINER, -5)],
        )
        later = ENDED + timedelta(hours=4)

        await dkg_operations.save_market_results(
            [make_result("market-1", later, None, version=2, outcome=31)],
            [make_payout("market-1", MINER, -7)],
        )
        corrected = await db_client.many(
            "SELECT miner_hotkey, payout_units FROM dkg_market_payouts ORDER BY miner_hotkey"
        )
        await dkg_operations.save_market_results(
            [make_result("market-1", later + timedelta(hours=1), None, version=3, outcome=None)],
            [],
        )

        assert corrected == [(MINER, -7)]
        assert await db_client.many(
            "SELECT outcome, reported_at, result_version FROM dkg_markets"
        ) == [(None, None, 3)]
        assert await db_client.many("SELECT * FROM dkg_market_payouts") == []
        assert await dkg_operations.get_last_result_decision() == later + timedelta(hours=1)

    async def test_a_reopened_market_is_not_cleaned_up_as_ended(
        self, dkg_operations: DkgDatabaseOperations, db_client: DatabaseClient
    ):
        await dkg_operations.save_markets([make_market("reopened")])
        await dkg_operations.save_trades([make_trade(1, "reopened", None)])
        await dkg_operations.save_market_results(
            [make_result("reopened", ENDED, None, version=2, outcome=None)], []
        )

        deleted = await dkg_operations.delete_expired(
            expired_until=ENDED + timedelta(days=1), batch_size=4000
        )

        assert deleted == 0
        assert await count(db_client, "dkg_markets") == 1
        assert await count(db_client, "dkg_market_trades") == 1

    async def test_only_stored_markets_are_found(self, dkg_operations: DkgDatabaseOperations):
        await dkg_operations.save_markets([make_market("market-1")])

        assert await dkg_operations.get_stored_market_ids(["market-1", "market-2"]) == {"market-1"}
        assert await dkg_operations.get_stored_market_ids([]) == set()

    async def test_a_market_ended_before_the_cutoff_goes_with_its_trades_and_payouts(
        self, dkg_operations: DkgDatabaseOperations, db_client: DatabaseClient
    ):
        await dkg_operations.save_markets(
            [make_market("old"), make_market("recent"), make_market("running")]
        )
        await dkg_operations.save_trades(
            [
                make_trade(1, "old", None),
                make_trade(2, "recent", None),
                make_trade(3, "running", None),
            ]
        )
        await dkg_operations.save_market_results(
            [make_result("old", ENDED), make_result("recent", ENDED + timedelta(days=30))],
            [make_payout("old", MINER, 1), make_payout("recent", MINER, 1)],
        )

        deleted = await dkg_operations.delete_expired(
            expired_until=ENDED + timedelta(days=1), batch_size=4000
        )

        assert deleted == 3
        assert [row[0] for row in await db_client.many("SELECT market_id FROM dkg_markets")] == [
            "recent",
            "running",
        ]
        assert await count(db_client, "dkg_market_trades") == 2
        assert await count(db_client, "dkg_market_payouts") == 1

    async def test_small_batches_delete_a_market_only_after_what_hangs_from_it(
        self, dkg_operations: DkgDatabaseOperations, db_client: DatabaseClient
    ):
        await dkg_operations.save_markets([make_market("old")])
        await dkg_operations.save_trades([make_trade(1, "old", None), make_trade(2, "old", None)])
        await dkg_operations.save_market_results(
            [make_result("old")], [make_payout("old", MINER, 1)]
        )
        expired_until = ENDED + timedelta(days=1)

        first = await dkg_operations.delete_expired(expired_until=expired_until, batch_size=1)

        assert first == 2
        assert await count(db_client, "dkg_markets") == 1
        while await dkg_operations.delete_expired(expired_until=expired_until, batch_size=1):
            pass
        assert await count(db_client, "dkg_markets") == 0
        assert await count(db_client, "dkg_market_trades") == 0
