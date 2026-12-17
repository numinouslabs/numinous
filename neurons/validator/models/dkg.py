from datetime import datetime

from pydantic import BaseModel, Json


class DkgRoundModel(BaseModel):
    round_id: str
    deadline_at: datetime
    horizon_end_at: datetime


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
