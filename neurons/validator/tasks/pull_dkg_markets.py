import json
from datetime import datetime, timezone

from neurons.validator.db.dkg_operations import DKG_HISTORY, DkgDatabaseOperations
from neurons.validator.models.dkg import (
    DkgMarketModel,
    DkgMarketPayoutModel,
    DkgMarketResultModel,
    DkgMarketTradeModel,
)
from neurons.validator.models.dkg_client import ExecutedTrade, MarketResult, OpenedMarket
from neurons.validator.numinous_client.dkg_client import DkgClient
from neurons.validator.scheduler.task import AbstractTask
from neurons.validator.utils.logger.logger import NuminousLogger


def _market_model(opened: OpenedMarket) -> DkgMarketModel:
    return DkgMarketModel(
        market_id=opened.id,
        head_id=opened.head_id,
        relation=opened.relation,
        tail_id=opened.tail_id,
        place_id=opened.place_id,
        opens_at=opened.opens_at,
        ends_at=opened.ends_at,
        opening_price=json.dumps([str(chance) for chance in opened.opening_price]),
        liquidity=str(opened.liquidity),
        subsidy_units=opened.subsidy_units,
        vault_address=opened.vault_address,
    )


def _trade_model(executed: ExecutedTrade) -> DkgMarketTradeModel:
    return DkgMarketTradeModel(
        number=executed.number,
        market_id=executed.market_id,
        miner_uid=executed.miner_uid,
        miner_hotkey=executed.miner_hotkey,
        shares=json.dumps(executed.shares) if executed.shares is not None else None,
        price=json.dumps([str(chance) for chance in executed.price]),
        price_version=executed.price_version,
        valid_until=executed.valid_until,
        limit_units=executed.limit_units,
        signature=executed.signature,
        executed_at=executed.executed_at,
    )


def _result_model(result: MarketResult) -> DkgMarketResultModel:
    return DkgMarketResultModel(
        market_id=result.market_id,
        version=result.version,
        outcome=result.outcome,
        reported_at=result.reported_at,
        decided_at=result.decided_at,
    )


def _payout_models(result: MarketResult) -> list[DkgMarketPayoutModel]:
    return [
        DkgMarketPayoutModel(market_id=result.market_id, **payout.model_dump())
        for payout in result.payouts
    ]


class PullDkgMarkets(AbstractTask):
    interval: float
    dkg_operations: DkgDatabaseOperations
    dkg_client: DkgClient
    logger: NuminousLogger

    def __init__(
        self,
        interval_seconds: float,
        dkg_operations: DkgDatabaseOperations,
        dkg_client: DkgClient,
        logger: NuminousLogger,
    ):
        if not isinstance(interval_seconds, float) or interval_seconds <= 0:
            raise ValueError("interval_seconds must be a positive number (float).")

        if not isinstance(dkg_operations, DkgDatabaseOperations):
            raise TypeError("dkg_operations must be an instance of DkgDatabaseOperations.")

        if not isinstance(dkg_client, DkgClient):
            raise TypeError("dkg_client must be an instance of DkgClient.")

        if not isinstance(logger, NuminousLogger):
            raise TypeError("logger must be an instance of NuminousLogger.")

        self.interval = interval_seconds
        self.dkg_operations = dkg_operations
        self.dkg_client = dkg_client
        self.logger = logger

    @property
    def name(self):
        return "pull-dkg-markets"

    @property
    def interval_seconds(self):
        return self.interval

    async def run(self):
        started_at = datetime.now(timezone.utc)
        history_start = started_at - DKG_HISTORY
        markets = await self.pull_opened_markets(history_start)
        # results first, so none is ever held without its trades
        results = await self.pull_results(history_start)
        trades = await self.pull_trades()
        await self.dkg_operations.record_market_pull(started_at)

        self.logger.info(
            "DKG markets pulled", extra={"markets": markets, "trades": trades, "results": results}
        )

    async def pull_opened_markets(self, history_start: datetime) -> int:
        # markets opened together carry the same moment, so the last one seen is asked again
        since = await self.dkg_operations.get_last_market_opening() or history_start
        pulled, offset = 0, 0

        while True:
            page = await self.dkg_client.get_opened_markets(since, offset)
            await self.dkg_operations.save_markets(
                [_market_model(opened) for opened in page.markets]
            )
            pulled += len(page.markets)

            if page.next_offset is None:
                return pulled

            offset = page.next_offset

    async def pull_trades(self) -> int:
        after = await self.dkg_operations.get_last_trade_number()
        pulled = 0

        while True:
            page = await self.dkg_client.get_trades(after)
            await self.dkg_operations.save_trades([_trade_model(trade) for trade in page.trades])
            pulled += len(page.trades)

            if page.next_after is None:
                return pulled

            after = page.next_after

    async def pull_results(self, history_start: datetime) -> int:
        # a result corrected by hand comes again with a later moment, so the last one seen is asked again
        since = await self.dkg_operations.get_last_result_decision() or history_start
        pulled, offset = 0, 0

        while True:
            page = await self.dkg_client.get_market_results(since, offset)
            stored = await self.dkg_operations.get_stored_market_ids(
                [result.market_id for result in page.results]
            )
            known = [result for result in page.results if result.market_id in stored]
            await self.dkg_operations.save_market_results(
                [_result_model(result) for result in known],
                [payout for result in known for payout in _payout_models(result)],
            )
            pulled += len(known)

            if page.next_offset is None:
                return pulled

            offset = page.next_offset
