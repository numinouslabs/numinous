from datetime import datetime

from pydantic import BaseModel, Json


class DkgRoundModel(BaseModel):
    round_id: str
    deadline_at: datetime
    horizon_end_at: datetime
    vault_share: float
    vault_hotkey: str | None


class DkgVaultFundingModel(BaseModel):
    vault_share: float
    vault_hotkey: str | None


class DkgQuestionModel(BaseModel):
    question_id: str
    round_id: str
    entity_id: str
    entity: str
    counterparty_id: str | None
    counterparty: str | None
    relationship: str | None
    relation: str | None
    horizon_end_at: datetime


class DkgForecastHashModel(BaseModel):
    miner_uid: int
    miner_hotkey: str
    question_id: str
    sealed_sha256: str
    received_at: datetime


class DkgForecastModel(BaseModel):
    miner_uid: int
    miner_hotkey: str
    question_id: str
    opened: str | None
    distributions: str | None
    baselines: str | None
    invalid_reason: str | None
    failed_check: str | None


class DkgStatementResultModel(BaseModel):
    miner_uid: int
    miner_hotkey: str
    question_id: str
    statement_position: int
    outcome: bool
    reason: str
    event_id: str | None
    reported_at: datetime | None
    judged_at: datetime
    baseline: float | None


class DkgMinerModel(BaseModel):
    miner_uid: int
    miner_hotkey: str
    registered_date: datetime


class DkgForecastPointsModel(BaseModel):
    miner_uid: int
    miner_hotkey: str
    points: float
    statements: int


class DkgDistributionStatementModel(BaseModel):
    miner_uid: int
    miner_hotkey: str
    question_id: str
    deadline_at: datetime
    closed: bool
    horizon_end_at: datetime
    judged: bool
    distribution: Json[list[float]]
    baseline: Json[list[float]] | None
    appeared_at: datetime | None
    event_id: str | None


class DkgScoreModel(BaseModel):
    miner_uid: int
    miner_hotkey: str
    scored_at: datetime
    score: float
    spec_version: int


class DkgMarketModel(BaseModel):
    market_id: str
    head_id: str
    relation: str
    tail_id: str
    place_id: str | None
    opens_at: datetime
    ends_at: datetime
    # the chances as exact decimal strings, in a JSON list
    opening_price: str
    liquidity: str
    subsidy_units: int
    vault_address: str


class DkgMarketTradeModel(BaseModel):
    number: int
    market_id: str
    miner_uid: int
    miner_hotkey: str
    # a JSON list, none on an exit
    shares: str | None
    price: str
    price_version: int
    valid_until: datetime
    limit_units: int
    signature: str
    executed_at: datetime


class DkgMarketResultModel(BaseModel):
    market_id: str
    version: int
    outcome: int | None
    reported_at: datetime | None
    decided_at: datetime


class DkgMarketPayoutModel(BaseModel):
    market_id: str
    miner_uid: int
    miner_hotkey: str
    payout_units: int


class DkgTraderProfitModel(BaseModel):
    miner_uid: int
    miner_hotkey: str
    scored_at: datetime
    profit_units: int
