from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, JsonValue


class KnownRelationship(BaseModel):
    model_config = ConfigDict(extra="allow")

    head: str
    relation: str
    tail: str


class QuestionResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    entity_id: str
    entity: str
    counterparty_id: str | None
    counterparty: str | None
    relationship: KnownRelationship | None
    relation: str | None
    place_id: str | None
    place: str | None
    horizon_end_at: datetime


class RoundResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    deadline_at: datetime
    horizon_end_at: datetime
    reveal_round: int
    questions: list[QuestionResponse]


class ReportedEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    description: str
    reported_at: datetime


class StatementStatus(BaseModel):
    model_config = ConfigDict(extra="allow")

    statement_position: int
    status: str
    reason: str | None
    event: ReportedEvent | None
    judged_at: datetime | None


class MinerForecastResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    round_id: str
    deadline_at: datetime
    horizon_end_at: datetime
    question: QuestionResponse
    received_at: datetime
    sealed_sha256: str
    state: str
    opened: dict[str, JsonValue] | None
    invalid_reason: str | None
    statements: list[StatementStatus]


class MinerForecastsPage(BaseModel):
    forecasts: list[MinerForecastResponse]
    next_offset: int | None


class ForecastReceipt(BaseModel):
    miner_hotkey: str
    question_id: str
    sealed_sha256: str
    received_at: datetime
    signer_hotkey: str
    signature: str


class Submission(BaseModel):
    round_id: str
    reveal_round: int
    sealed: str
    signature: str
    receipt: ForecastReceipt


class ForecastError(BaseModel):
    path: str
    message: str


class MarketStatus(StrEnum):
    OPENING = "opening"
    OPEN = "open"
    PAUSED = "paused"
    ENDED = "ended"
    RESOLVED = "resolved"
    FINALIZING = "finalizing"
    PAID = "paid"
    VOIDED = "voided"


class MarketResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    head: str
    relation: str
    tail: str
    place: str | None
    opens_at: datetime
    ends_at: datetime
    price: list[Decimal]
    price_version: int
    liquidity: Decimal
    vault_address: str
    status: MarketStatus
    status_until: datetime | None
    disputable: bool
    result_version: int | None
    outcome: int | None
    reported_at: datetime | None
    reason: str | None
    payout_units: int | None


class DisputeResponse(BaseModel):
    market_id: str
    result_version: int | None
    received_at: datetime


class MarketsPage(BaseModel):
    markets: list[MarketResponse]
    next_offset: int | None


class PositionResponse(BaseModel):
    market_id: str
    payoff: list[Decimal]
    margin_units: int


class PositionsPage(BaseModel):
    positions: list[PositionResponse]
    next_offset: int | None


class TradeReceipt(BaseModel):
    miner_hotkey: str
    market_id: str
    number: int
    price_version: int
    trade_signature: str
    signer_hotkey: str
    signature: str


class TradeResponse(BaseModel):
    number: int
    price_version: int
    price: list[Decimal]
    margin_units: int
    receipt: TradeReceipt


class VaultInUse(BaseModel):
    address: str | None
