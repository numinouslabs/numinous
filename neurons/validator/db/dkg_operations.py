from datetime import datetime, timedelta
from typing import Iterable

from pydantic import BaseModel

from neurons.validator.db.client import DatabaseClient
from neurons.validator.models.dkg import (
    DkgDistributionStatementModel,
    DkgForecastHashModel,
    DkgForecastModel,
    DkgForecastPointsModel,
    DkgMarketModel,
    DkgMarketPayoutModel,
    DkgMarketResultModel,
    DkgMarketTradeModel,
    DkgMinerModel,
    DkgQuestionModel,
    DkgRoundModel,
    DkgScoreModel,
    DkgStatementResultModel,
    DkgTraderProfitModel,
    DkgVaultFundingModel,
)

DKG_HISTORY = timedelta(days=90)

_JUDGED = """
    SELECT
        result.miner_uid,
        result.miner_hotkey,
        result.question_id,
        result.statement_position,
        result.outcome,
        result.event_id,
        result.reported_at,
        result.judged_at,
        result.reason = 'VOID' AS void,
        COALESCE(result.baseline, 0) AS baseline,
        result.outcome = 1 AND asked.relation IS NULL AND ROW_NUMBER() OVER (
            PARTITION BY
                result.miner_uid,
                result.miner_hotkey,
                result.outcome,
                result.event_id,
                asked.relation IS NULL
            ORDER BY hash.received_at, result.question_id, result.statement_position
        ) > 1 AS repeat
    FROM dkg_statement_results AS result
    JOIN dkg_forecast_hashes AS hash
        USING (miner_uid, miner_hotkey, question_id)
    JOIN dkg_questions AS asked
        USING (question_id)
    WHERE
        julianday(result.judged_at) < julianday(:judged_before)
        AND NOT EXISTS (
            SELECT 1 FROM dkg_forecasts AS failed
            WHERE
                failed.miner_uid = result.miner_uid
                AND failed.miner_hotkey = result.miner_hotkey
                AND failed.question_id = result.question_id
                AND failed.failed_check IS NOT NULL
        )
"""

_EXPIRED_QUESTIONS = """
    SELECT question_id FROM dkg_questions
    JOIN dkg_rounds USING (round_id)
    WHERE julianday(dkg_rounds.deadline_at) <= julianday(:expired_until)
"""

_DELETE_EXPIRED = [
    f"""
        DELETE FROM dkg_statement_results WHERE ROWID IN (
            SELECT ROWID FROM dkg_statement_results
            WHERE question_id IN ({_EXPIRED_QUESTIONS})
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    f"""
        DELETE FROM dkg_forecasts WHERE ROWID IN (
            SELECT forecast.ROWID FROM dkg_forecasts AS forecast
            WHERE
                forecast.question_id IN ({_EXPIRED_QUESTIONS})
                AND NOT EXISTS (
                    SELECT 1 FROM dkg_statement_results AS result
                    WHERE
                        result.miner_uid = forecast.miner_uid
                        AND result.miner_hotkey = forecast.miner_hotkey
                        AND result.question_id = forecast.question_id
                )
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    f"""
        DELETE FROM dkg_forecast_hashes WHERE ROWID IN (
            SELECT hash.ROWID FROM dkg_forecast_hashes AS hash
            WHERE
                hash.question_id IN ({_EXPIRED_QUESTIONS})
                AND NOT EXISTS (
                    SELECT 1 FROM dkg_forecasts AS forecast
                    WHERE
                        forecast.miner_uid = hash.miner_uid
                        AND forecast.miner_hotkey = hash.miner_hotkey
                        AND forecast.question_id = hash.question_id
                )
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    f"""
        DELETE FROM dkg_questions WHERE ROWID IN (
            SELECT question.ROWID FROM dkg_questions AS question
            WHERE
                question.question_id IN ({_EXPIRED_QUESTIONS})
                AND NOT EXISTS (
                    SELECT 1 FROM dkg_forecast_hashes AS hash
                    WHERE hash.question_id = question.question_id
                )
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    """
        DELETE FROM dkg_rounds WHERE ROWID IN (
            SELECT closed_round.ROWID FROM dkg_rounds AS closed_round
            WHERE
                julianday(closed_round.deadline_at) <= julianday(:expired_until)
                AND NOT EXISTS (
                    SELECT 1 FROM dkg_questions AS question
                    WHERE question.round_id = closed_round.round_id
                )
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
]

_EXPIRED_MARKETS = """
    SELECT market_id FROM dkg_markets
    WHERE outcome IS NOT NULL AND julianday(result_decided_at) <= julianday(:expired_until)
"""

_RUNNING_AT_THE_MOMENT = """
    outcome IS NULL OR julianday(result_decided_at) > julianday(:moment)
"""

_ENDED_IN_THE_WINDOW = """
    outcome IS NOT NULL
    AND julianday(result_decided_at) > julianday(:ended_after)
    AND julianday(result_decided_at) <= julianday(:moment)
"""

_DELETE_EXPIRED_RECORDS = [
    """
        DELETE FROM dkg_trader_profits WHERE ROWID IN (
            SELECT ROWID FROM dkg_trader_profits
            WHERE julianday(scored_at) <= julianday(:expired_until)
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    """
        DELETE FROM dkg_trader_scorings WHERE ROWID IN (
            SELECT ROWID FROM dkg_trader_scorings
            WHERE julianday(scored_at) <= julianday(:expired_until)
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    """
        DELETE FROM dkg_market_pulls WHERE ROWID IN (
            SELECT ROWID FROM dkg_market_pulls
            WHERE
                julianday(started_at) <= julianday(:expired_until)
                AND started_at != (SELECT MAX(started_at) FROM dkg_market_pulls)
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    """
        DELETE FROM dkg_scores WHERE ROWID IN (
            SELECT ROWID FROM dkg_scores
            WHERE julianday(scored_at) <= julianday(:expired_until)
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    f"""
        DELETE FROM dkg_market_payouts WHERE ROWID IN (
            SELECT ROWID FROM dkg_market_payouts
            WHERE market_id IN ({_EXPIRED_MARKETS})
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    f"""
        DELETE FROM dkg_market_trades WHERE ROWID IN (
            SELECT ROWID FROM dkg_market_trades
            WHERE market_id IN ({_EXPIRED_MARKETS})
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    """
        DELETE FROM dkg_markets WHERE ROWID IN (
            SELECT market.ROWID FROM dkg_markets AS market
            WHERE
                market.outcome IS NOT NULL
                AND julianday(market.result_decided_at) <= julianday(:expired_until)
                AND NOT EXISTS (
                    SELECT 1 FROM dkg_market_trades AS trade
                    WHERE trade.market_id = market.market_id
                )
                AND NOT EXISTS (
                    SELECT 1 FROM dkg_market_payouts AS payout
                    WHERE payout.market_id = market.market_id
                )
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
    """
        DELETE FROM dkg_results_pulls WHERE ROWID IN (
            SELECT ROWID FROM dkg_results_pulls
            WHERE
                julianday(started_at) <= julianday(:expired_until)
                AND started_at != (SELECT MAX(started_at) FROM dkg_results_pulls)
            LIMIT :batch_size
        )
        RETURNING ROWID
    """,
]


def _columns(model: type[BaseModel]) -> list[str]:
    return list(model.model_fields)


def _rows(records: Iterable[BaseModel]) -> list[tuple]:
    return [tuple(record.model_dump(mode="json").values()) for record in records]


def _insert(table: str, model: type[BaseModel]) -> str:
    columns = _columns(model)
    placeholders = ", ".join(["?"] * len(columns))
    return f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"


def _insert_ignoring_repeats(table: str, model: type[BaseModel]) -> str:
    return f"{_insert(table, model)} ON CONFLICT DO NOTHING"


def _insert_overwriting_repeats(table: str, model: type[BaseModel], key: list[str]) -> str:
    updates = ", ".join(
        f"{column} = excluded.{column}" for column in _columns(model) if column not in key
    )
    return (
        f"{_insert(table, model)} ON CONFLICT ({', '.join(key)}) "
        f"DO UPDATE SET {updates}, updated_at = CURRENT_TIMESTAMP"
    )


_SAVE_FORECAST = f"""
    {_insert("dkg_forecasts", DkgForecastModel)}
    ON CONFLICT (miner_uid, miner_hotkey, question_id) DO UPDATE SET
        opened = CASE
            WHEN excluded.invalid_reason IS NULL THEN COALESCE(excluded.opened, opened)
        END,
        distributions = excluded.distributions,
        baselines = excluded.baselines,
        invalid_reason = excluded.invalid_reason,
        failed_check = COALESCE(excluded.failed_check, failed_check),
        updated_at = CURRENT_TIMESTAMP
"""


class DkgDatabaseOperations:
    __db_client: DatabaseClient

    def __init__(self, db_client: DatabaseClient):
        if not isinstance(db_client, DatabaseClient):
            raise TypeError("db_client must be an instance of DatabaseClient.")

        self.__db_client = db_client

    async def save_round(
        self, closed_round: DkgRoundModel, questions: list[DkgQuestionModel]
    ) -> None:
        await self.__db_client.insert_many(
            _insert_ignoring_repeats("dkg_rounds", DkgRoundModel), _rows([closed_round])
        )
        await self.__db_client.insert_many(
            _insert_ignoring_repeats("dkg_questions", DkgQuestionModel), _rows(questions)
        )

    async def save_forecast_hashes(self, hashes: list[DkgForecastHashModel]) -> None:
        await self.__db_client.insert_many(
            _insert_ignoring_repeats("dkg_forecast_hashes", DkgForecastHashModel), _rows(hashes)
        )

    async def mark_round_hashes_pulled(self, round_id: str) -> None:
        await self.__db_client.update(
            """
                UPDATE dkg_rounds
                SET hashes_pulled_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
                WHERE round_id = ?
            """,
            [round_id],
        )

    async def get_last_complete_round_deadline(self) -> datetime | None:
        row = await self.__db_client.one(
            """
                SELECT MAX(deadline_at) FROM dkg_rounds WHERE hashes_pulled_at IS NOT NULL
            """
        )
        return datetime.fromisoformat(row[0]) if row[0] else None

    async def get_forecast_hashes(self, question_ids: list[str]) -> list[DkgForecastHashModel]:
        if not question_ids:
            return []

        placeholders = ", ".join(["?"] * len(question_ids))
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgForecastHashModel))}
                FROM dkg_forecast_hashes
                WHERE question_id IN ({placeholders})
            """,
            question_ids,
            use_row_factory=True,
        )
        return [DkgForecastHashModel(**dict(row)) for row in rows]

    async def save_forecasts(
        self, forecasts: list[DkgForecastModel], results: list[DkgStatementResultModel]
    ) -> None:
        await self.__db_client.insert_many(_SAVE_FORECAST, _rows(forecasts))
        await self.__db_client.insert_many(
            _insert_overwriting_repeats(
                "dkg_statement_results",
                DkgStatementResultModel,
                ["miner_uid", "miner_hotkey", "question_id", "statement_position"],
            ),
            _rows(results),
        )

    async def record_results_pull(self, started_at: datetime) -> None:
        await self.__db_client.insert(
            """
                INSERT INTO dkg_results_pulls (started_at) VALUES (?)
            """,
            [started_at.isoformat()],
        )

    async def get_last_results_pull(self) -> datetime | None:
        row = await self.__db_client.one(
            """
                SELECT MAX(started_at) FROM dkg_results_pulls
            """
        )
        return datetime.fromisoformat(row[0]) if row[0] else None

    async def save_markets(self, markets: list[DkgMarketModel]) -> None:
        await self.__db_client.insert_many(
            _insert_ignoring_repeats("dkg_markets", DkgMarketModel), _rows(markets)
        )

    async def save_trades(self, trades: list[DkgMarketTradeModel]) -> None:
        await self.__db_client.insert_many(
            _insert_ignoring_repeats("dkg_market_trades", DkgMarketTradeModel), _rows(trades)
        )

    async def save_market_results(
        self, results: list[DkgMarketResultModel], payouts: list[DkgMarketPayoutModel]
    ) -> None:
        for result in results:
            await self.__db_client.update(
                """
                    UPDATE dkg_markets
                    SET
                        outcome = ?,
                        reported_at = ?,
                        result_version = ?,
                        result_decided_at = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE market_id = ?
                """,
                [
                    result.outcome,
                    result.reported_at.isoformat() if result.reported_at else None,
                    result.version,
                    result.decided_at.isoformat(),
                    result.market_id,
                ],
            )
            # a corrected result can leave a miner out, so the payouts held are replaced as a whole
            await self.__db_client.delete(
                """
                    DELETE FROM dkg_market_payouts WHERE market_id = ? RETURNING ROWID
                """,
                [result.market_id],
            )

        await self.__db_client.insert_many(
            _insert_overwriting_repeats(
                "dkg_market_payouts", DkgMarketPayoutModel, ["market_id", "miner_hotkey"]
            ),
            _rows(payouts),
        )

    async def get_stored_market_ids(self, market_ids: list[str]) -> set[str]:
        if not market_ids:
            return set()

        placeholders = ", ".join(["?"] * len(market_ids))
        rows = await self.__db_client.many(
            f"""
                SELECT market_id FROM dkg_markets WHERE market_id IN ({placeholders})
            """,
            market_ids,
        )
        return {row[0] for row in rows}

    async def get_last_market_opening(self) -> datetime | None:
        row = await self.__db_client.one(
            """
                SELECT MAX(opens_at) FROM dkg_markets
            """
        )
        return datetime.fromisoformat(row[0]) if row[0] else None

    async def get_last_trade_number(self) -> int:
        row = await self.__db_client.one(
            """
                SELECT COALESCE(MAX(number), 0) FROM dkg_market_trades
            """
        )
        return row[0]

    async def get_last_result_decision(self) -> datetime | None:
        row = await self.__db_client.one(
            """
                SELECT MAX(result_decided_at) FROM dkg_markets
            """
        )
        return datetime.fromisoformat(row[0]) if row[0] else None

    async def record_market_pull(self, started_at: datetime) -> None:
        await self.__db_client.insert(
            """
                INSERT INTO dkg_market_pulls (started_at) VALUES (?)
            """,
            [started_at.isoformat()],
        )

    async def get_last_market_pull(self) -> datetime | None:
        row = await self.__db_client.one(
            """
                SELECT MAX(started_at) FROM dkg_market_pulls
            """
        )
        return datetime.fromisoformat(row[0]) if row[0] else None

    async def get_running_markets(self, moment: datetime) -> list[DkgMarketModel]:
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgMarketModel))} FROM dkg_markets
                WHERE
                    julianday(opens_at) <= julianday(:moment)
                    AND ({_RUNNING_AT_THE_MOMENT})
                ORDER BY market_id
            """,
            {"moment": moment.isoformat()},
            use_row_factory=True,
        )
        return [DkgMarketModel(**dict(row)) for row in rows]

    async def get_ended_markets_to_replay(
        self, ended_after: datetime, moment: datetime
    ) -> list[tuple[DkgMarketModel, DkgMarketResultModel]]:
        rows = await self.__db_client.many(
            f"""
                SELECT
                    {', '.join(_columns(DkgMarketModel))},
                    outcome,
                    reported_at,
                    result_version AS version,
                    result_decided_at AS decided_at
                FROM dkg_markets
                WHERE {_ENDED_IN_THE_WINDOW} AND replayed_version IS NOT result_version
                ORDER BY market_id
            """,
            {"ended_after": ended_after.isoformat(), "moment": moment.isoformat()},
            use_row_factory=True,
        )
        return [(DkgMarketModel(**dict(row)), DkgMarketResultModel(**dict(row))) for row in rows]

    async def get_market_trades(
        self, market_id: str, moment: datetime
    ) -> list[DkgMarketTradeModel]:
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgMarketTradeModel))} FROM dkg_market_trades
                WHERE market_id = ? AND julianday(executed_at) <= julianday(?)
                ORDER BY price_version
            """,
            [market_id, moment.isoformat()],
            use_row_factory=True,
        )
        return [DkgMarketTradeModel(**dict(row)) for row in rows]

    async def get_market_payouts(self, market_id: str) -> list[DkgMarketPayoutModel]:
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgMarketPayoutModel))} FROM dkg_market_payouts
                WHERE market_id = ?
            """,
            [market_id],
            use_row_factory=True,
        )
        return [DkgMarketPayoutModel(**dict(row)) for row in rows]

    async def mark_replayed(self, market_id: str, version: int) -> None:
        await self.__db_client.update(
            """
                UPDATE dkg_markets
                SET replayed_version = ?, updated_at = CURRENT_TIMESTAMP
                WHERE market_id = ?
            """,
            [version, market_id],
        )

    async def get_replayed_payouts(
        self, ended_after: datetime, moment: datetime
    ) -> list[DkgMarketPayoutModel]:
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgMarketPayoutModel))} FROM dkg_market_payouts
                WHERE market_id IN (
                    SELECT market_id FROM dkg_markets
                    WHERE {_ENDED_IN_THE_WINDOW} AND replayed_version = result_version
                )
            """,
            {"ended_after": ended_after.isoformat(), "moment": moment.isoformat()},
            use_row_factory=True,
        )
        return [DkgMarketPayoutModel(**dict(row)) for row in rows]

    async def save_trader_profits(
        self, scored_at: datetime, profits: list[DkgTraderProfitModel]
    ) -> None:
        await self.__db_client.insert_many(
            _insert_ignoring_repeats("dkg_trader_profits", DkgTraderProfitModel), _rows(profits)
        )
        await self.__db_client.insert(
            """
                INSERT INTO dkg_trader_scorings (scored_at) VALUES (?)
            """,
            [scored_at.isoformat()],
        )

    async def get_latest_trader_profits(self, scored_until: datetime) -> list[DkgTraderProfitModel]:
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgTraderProfitModel))}
                FROM dkg_trader_profits
                WHERE julianday(scored_at) = (
                    SELECT MAX(julianday(scored_at)) FROM dkg_trader_scorings
                    WHERE julianday(scored_at) <= julianday(?)
                )
            """,
            [scored_until.isoformat()],
            use_row_factory=True,
        )
        return [DkgTraderProfitModel(**dict(row)) for row in rows]

    async def get_vault_funding(self) -> DkgVaultFundingModel | None:
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgVaultFundingModel))}
                FROM dkg_rounds
                ORDER BY julianday(deadline_at) DESC
                LIMIT 1
            """,
            use_row_factory=True,
        )
        return DkgVaultFundingModel(**dict(rows[0])) if rows else None

    async def get_last_trader_scoring(self) -> datetime | None:
        row = await self.__db_client.one(
            """
                SELECT MAX(scored_at) FROM dkg_trader_scorings
            """
        )
        return datetime.fromisoformat(row[0]) if row[0] else None

    async def get_current_miners(self) -> list[DkgMinerModel]:
        rows = await self.__db_client.many(
            """
                SELECT CAST(miner_uid AS INTEGER) AS miner_uid, miner_hotkey, registered_date
                FROM miners
                WHERE blocktime = (SELECT MAX(blocktime) FROM miners)
            """,
            use_row_factory=True,
        )
        return [DkgMinerModel(**dict(row)) for row in rows]

    async def get_miners_count(self) -> int:
        row = await self.__db_client.one(
            """
                SELECT COUNT(*) FROM miners
            """
        )

        return row[0]

    async def upsert_miners(self, miners: list[list[any]]) -> None:
        return await self.__db_client.insert_many(
            """
                INSERT INTO miners
                    (
                        miner_uid,
                        miner_hotkey,
                        node_ip,
                        registered_date,
                        last_updated,
                        blocktime,
                        blocklisted
                    )
                VALUES
                    (
                        ?,
                        ?,
                        ?,
                        ?,
                        CURRENT_TIMESTAMP,
                        ?,
                        FALSE
                    )
                ON CONFLICT
                    (miner_hotkey, miner_uid)
                DO UPDATE
                    set node_ip = ?,
                    registered_date = excluded.registered_date,
                    last_updated = CURRENT_TIMESTAMP,
                    blocktime = ?
            """,
            miners,
        )

    async def vacuum_database(self, pages: int):
        await self.__db_client.script(f"PRAGMA incremental_vacuum({pages})")

    async def get_forecast_points(
        self, judged_after: datetime, judged_before: datetime
    ) -> list[DkgForecastPointsModel]:
        rows = await self.__db_client.many(
            f"""
                WITH judged AS ({_JUDGED}),
                in_or_out_of_window AS (
                    SELECT *, julianday(judged_at) > julianday(:judged_after) AS in_window
                    FROM judged
                ),
                counted AS (
                    SELECT
                        miner_uid,
                        miner_hotkey,
                        question_id,
                        SUM(
                            CASE
                                WHEN NOT in_window OR repeat OR void THEN 0
                                WHEN outcome = 1 THEN 1 - baseline
                                ELSE -baseline
                            END
                        ) AS points,
                        SUM(repeat OR void) AS left_out
                    FROM in_or_out_of_window
                    GROUP BY miner_uid, miner_hotkey, question_id
                    HAVING SUM(in_window AND NOT repeat AND NOT void) > 0
                )
                SELECT
                    counted.miner_uid,
                    counted.miner_hotkey,
                    counted.points,
                    json_array_length(forecast.opened, '$.statements') - counted.left_out
                        AS statements
                FROM counted
                JOIN dkg_forecasts AS forecast
                    USING (miner_uid, miner_hotkey, question_id)
                WHERE forecast.distributions IS NULL
            """,
            {"judged_after": judged_after.isoformat(), "judged_before": judged_before.isoformat()},
            use_row_factory=True,
        )
        return [DkgForecastPointsModel(**dict(row)) for row in rows]

    async def get_distribution_statements(
        self, deadline_after: datetime, moment: datetime
    ) -> list[DkgDistributionStatementModel]:
        rows = await self.__db_client.many(
            f"""
                WITH judged AS ({_JUDGED})
                SELECT
                    forecast.miner_uid,
                    forecast.miner_hotkey,
                    forecast.question_id,
                    closed_round.deadline_at,
                    question.relation IS NOT NULL AS closed,
                    question.horizon_end_at,
                    judged.outcome IS NOT NULL AS judged,
                    statement.value AS distribution,
                    json_extract(forecast.baselines, '$[' || statement.key || ']') AS baseline,
                    CASE WHEN judged.outcome = 1 THEN judged.reported_at END AS appeared_at,
                    CASE WHEN judged.outcome = 1 THEN judged.event_id END AS event_id
                FROM dkg_forecasts AS forecast
                JOIN dkg_questions AS question
                    ON question.question_id = forecast.question_id
                JOIN dkg_rounds AS closed_round
                    ON closed_round.round_id = question.round_id
                JOIN json_each(forecast.distributions) AS statement
                LEFT JOIN judged
                    ON judged.miner_uid = forecast.miner_uid
                    AND judged.miner_hotkey = forecast.miner_hotkey
                    AND judged.question_id = forecast.question_id
                    AND judged.statement_position = statement.key
                WHERE
                    forecast.failed_check IS NULL
                    AND julianday(closed_round.deadline_at) > julianday(:deadline_after)
                    AND julianday(closed_round.deadline_at) < julianday(:judged_before)
                    AND NOT COALESCE(judged.void OR judged.repeat, 0)
            """,
            {"deadline_after": deadline_after.isoformat(), "judged_before": moment.isoformat()},
            use_row_factory=True,
        )
        return [DkgDistributionStatementModel(**dict(row)) for row in rows]

    async def get_last_scored_at(self) -> datetime | None:
        row = await self.__db_client.one(
            """
                SELECT MAX(scored_at) FROM dkg_scores
            """
        )
        return datetime.fromisoformat(row[0]) if row[0] else None

    async def save_scores(self, scores: list[DkgScoreModel]) -> None:
        await self.__db_client.insert_many(_insert("dkg_scores", DkgScoreModel), _rows(scores))

    async def get_latest_scores(self, scored_until: datetime) -> list[DkgScoreModel]:
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgScoreModel))}
                FROM dkg_scores
                WHERE scored_at = (
                    SELECT MAX(scored_at) FROM dkg_scores
                    WHERE julianday(scored_at) <= julianday(?)
                )
            """,
            [scored_until.isoformat()],
            use_row_factory=True,
        )
        return [DkgScoreModel(**dict(row)) for row in rows]

    async def get_unposted_scores(self) -> list[DkgScoreModel]:
        rows = await self.__db_client.many(
            f"""
                SELECT {', '.join(_columns(DkgScoreModel))}
                FROM dkg_scores
                WHERE posted_at IS NULL
                ORDER BY julianday(scored_at), miner_uid
            """,
            use_row_factory=True,
        )
        return [DkgScoreModel(**dict(row)) for row in rows]

    async def mark_scores_posted(self, scored_at: datetime) -> None:
        await self.__db_client.update(
            """
                UPDATE dkg_scores
                SET posted_at = CURRENT_TIMESTAMP
                WHERE julianday(scored_at) = julianday(?)
            """,
            [scored_at.isoformat()],
        )

    async def delete_expired(self, expired_until: datetime, batch_size: int) -> int:
        parameters = {"expired_until": expired_until.isoformat(), "batch_size": batch_size}
        deleted = 0

        for query in _DELETE_EXPIRED_RECORDS:
            deleted += len(await self.__db_client.delete(query, parameters))

        expired_round = await self.__db_client.one(
            """
                SELECT 1 FROM dkg_rounds
                WHERE julianday(deadline_at) <= julianday(:expired_until)
                LIMIT 1
            """,
            parameters,
        )
        if expired_round is None:
            return deleted

        for query in _DELETE_EXPIRED:
            deleted += len(await self.__db_client.delete(query, parameters))

        return deleted
