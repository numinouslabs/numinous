import asyncio
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone

from neurons.validator.db.dkg_operations import DkgDatabaseOperations
from neurons.validator.models.dkg import (
    DkgMarketModel,
    DkgMarketPayoutModel,
    DkgMarketResultModel,
    DkgMarketTradeModel,
    DkgTraderProfitModel,
)
from neurons.validator.scheduler.task import AbstractTask
from neurons.validator.tasks.score_dkg_miners import SCORE_WINDOW, last_scoring_moment
from neurons.validator.utils.logger.logger import NuminousLogger
from neurons.validator.utils.trading.replay import (
    Miner,
    check_result,
    payouts_of_result,
    profits_while_running,
    replay_trades,
)


def _check_ended_market(
    market: DkgMarketModel,
    trades: Sequence[DkgMarketTradeModel],
    result: DkgMarketResultModel,
    served: Sequence[DkgMarketPayoutModel],
    chain_id: int,
) -> None:
    replayed = replay_trades(market, trades, chain_id)
    check_result(payouts_of_result(market, replayed, result.reported_at), result, served)


def _profits_of_running_market(
    market: DkgMarketModel, trades: Sequence[DkgMarketTradeModel], chain_id: int, moment: datetime
) -> dict[Miner, int]:
    return profits_while_running(market, replay_trades(market, trades, chain_id), moment)


class ScoreDkgTraders(AbstractTask):
    interval: float
    dkg_operations: DkgDatabaseOperations
    logger: NuminousLogger
    chain_id: int

    def __init__(
        self,
        interval_seconds: float,
        dkg_operations: DkgDatabaseOperations,
        logger: NuminousLogger,
        chain_id: int,
    ):
        if not isinstance(interval_seconds, float) or interval_seconds <= 0:
            raise ValueError("interval_seconds must be a positive number (float).")

        if not isinstance(dkg_operations, DkgDatabaseOperations):
            raise TypeError("dkg_operations must be an instance of DkgDatabaseOperations.")

        if not isinstance(logger, NuminousLogger):
            raise TypeError("logger must be an instance of NuminousLogger.")

        if not isinstance(chain_id, int):
            raise TypeError("chain_id must be an integer.")

        self.interval = interval_seconds
        self.dkg_operations = dkg_operations
        self.logger = logger
        self.chain_id = chain_id

    @property
    def name(self):
        return "score-dkg-traders"

    @property
    def interval_seconds(self):
        return self.interval

    async def run(self):
        moment = last_scoring_moment(datetime.now(timezone.utc))

        if await self.dkg_operations.get_last_trader_scoring() == moment:
            return

        last_pull = await self.dkg_operations.get_last_market_pull()
        if last_pull is None or last_pull <= moment:
            self.logger.debug(
                "Trader scoring waits for a markets pull after its moment",
                extra={"moment": moment.isoformat()},
            )
            return

        await self.score(moment)

    async def score(self, moment: datetime):
        ended_after = moment - SCORE_WINDOW
        profits: dict[Miner, int] = defaultdict(int)
        running, not_replayed = 0, 0

        ended = await self.dkg_operations.get_ended_markets_to_replay(ended_after, moment)
        for market, result in ended:
            not_replayed += not await self._replay_ended(market, result, moment)

        for market in await self.dkg_operations.get_running_markets(moment):
            found = await self._profits_while_running(market, moment)
            running += found is not None
            not_replayed += found is None
            for miner, units in (found or {}).items():
                profits[miner] += units

        for payout in await self.dkg_operations.get_replayed_payouts(ended_after, moment):
            profits[(payout.miner_uid, payout.miner_hotkey)] += payout.payout_units

        await self.dkg_operations.save_trader_profits(
            moment,
            [
                DkgTraderProfitModel(
                    miner_uid=uid, miner_hotkey=hotkey, scored_at=moment, profit_units=units
                )
                for (uid, hotkey), units in profits.items()
            ],
        )

        self.logger.info(
            "DKG traders scored",
            extra={
                "moment": moment.isoformat(),
                "traders": len(profits),
                "traders_with_a_profit": sum(units > 0 for units in profits.values()),
                "running_markets": running,
                "ended_markets_replayed": len(ended),
                "markets_that_failed_the_replay": not_replayed,
            },
        )

    async def _replay_ended(
        self, market: DkgMarketModel, result: DkgMarketResultModel, moment: datetime
    ) -> bool:
        trades = await self.dkg_operations.get_market_trades(market.market_id, moment)
        served = await self.dkg_operations.get_market_payouts(market.market_id)
        try:
            await asyncio.to_thread(
                _check_ended_market, market, trades, result, served, self.chain_id
            )
        except Exception as error:
            self._log_failed_replay(market, error)
            return False

        await self.dkg_operations.mark_replayed(market.market_id, result.version)
        return True

    async def _profits_while_running(
        self, market: DkgMarketModel, moment: datetime
    ) -> dict[Miner, int] | None:
        trades = await self.dkg_operations.get_market_trades(market.market_id, moment)
        try:
            return await asyncio.to_thread(
                _profits_of_running_market, market, trades, self.chain_id, moment
            )
        except Exception as error:
            self._log_failed_replay(market, error)
            return None

    def _log_failed_replay(self, market: DkgMarketModel, error: Exception) -> None:
        self.logger.error(
            "A market failed the replay and does not count",
            extra={"market_id": market.market_id, "reason": str(error)},
        )
