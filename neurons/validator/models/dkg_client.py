from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, JsonValue


class DkgQuestionRelationship(BaseModel):
    head: str
    relation: str
    tail: str


class DkgQuestionResponse(BaseModel):
    id: str
    entity_id: str
    entity: str
    counterparty_id: str | None
    counterparty: str | None
    relationship: DkgQuestionRelationship | None
    relation: str | None
    horizon_end_at: datetime


class DkgRoundResponse(BaseModel):
    id: str
    deadline_at: datetime
    horizon_end_at: datetime
    vault_share: float
    vault_hotkey: str | None
    questions: list[DkgQuestionResponse]


class ClosedRoundsPage(BaseModel):
    rounds: list[DkgRoundResponse]
    next_offset: int | None


class ForecastHash(BaseModel):
    miner_uid: int
    miner_hotkey: str
    question_id: str
    sealed_sha256: str
    received_at: datetime


class RoundHashesPage(BaseModel):
    forecasts: list[ForecastHash]
    next_offset: int | None


class StatementResult(BaseModel):
    statement_position: int
    outcome: bool
    reason: str
    event_id: str | None
    reported_at: datetime | None
    judged_at: datetime
    baseline: float | None = None


class ReleasedForecastResponse(BaseModel):
    miner_uid: int
    miner_hotkey: str
    question_id: str
    deadline_at: datetime
    sealed: str | None
    signature: str | None
    opened: dict[str, JsonValue] | None
    distributions: list[list[float]] | None = None
    baselines: list[list[float] | None] | None = None
    invalid_reason: str | None
    results: list[StatementResult]


class ResultsPage(BaseModel):
    forecasts: list[ReleasedForecastResponse]
    next_offset: int | None


class MinerScore(BaseModel):
    miner_uid: int
    miner_hotkey: str
    score: float


class ScoringRun(BaseModel):
    scored_at: datetime
    spec_version: int
    scores: list[MinerScore]


class StoredScores(BaseModel):
    stored: int


class OpenedMarket(BaseModel):
    id: str
    head_id: str
    relation: str
    tail_id: str
    place_id: str | None
    opens_at: datetime
    ends_at: datetime
    opening_price: list[Decimal]
    liquidity: Decimal
    subsidy_units: int
    vault_address: str


class OpenedMarketsPage(BaseModel):
    markets: list[OpenedMarket]
    next_offset: int | None


class ExecutedTrade(BaseModel):
    number: int
    market_id: str
    miner_uid: int
    miner_hotkey: str
    shares: list[str] | None
    price: list[Decimal]
    price_version: int
    valid_until: datetime
    limit_units: int
    signature: str
    executed_at: datetime


class ExecutedTradesPage(BaseModel):
    trades: list[ExecutedTrade]
    next_after: int | None


class MinerPayout(BaseModel):
    miner_uid: int
    miner_hotkey: str
    payout_units: int


class MarketResult(BaseModel):
    market_id: str
    version: int
    # none when the market was reopened: it runs again and has no result
    outcome: int | None
    reported_at: datetime | None
    decided_at: datetime
    payouts: list[MinerPayout]


class MarketResultsPage(BaseModel):
    results: list[MarketResult]
    next_offset: int | None
