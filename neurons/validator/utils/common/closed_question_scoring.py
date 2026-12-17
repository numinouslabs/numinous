from datetime import datetime
from typing import Sequence

from neurons.validator.utils.common.distribution_scoring import (
    NOT_WITHIN_HORIZON,
    days_passed,
    outcome_day,
    points_while_not_appeared,
    statement_points_so_far,
)


def closed_answer_points(
    miner_probabilities: Sequence[float],
    house_probabilities: Sequence[float],
    deadline_at: datetime,
    question_end_at: datetime,
    appeared_at: datetime | None,
) -> float:
    return statement_points_so_far(
        miner_probabilities,
        house_probabilities,
        outcome_day(deadline_at, appeared_at),
        days_passed(deadline_at, question_end_at),
    )


def closed_answer_points_while_waiting(
    miner_probabilities: Sequence[float],
    house_probabilities: Sequence[float],
    deadline_at: datetime,
    question_end_at: datetime,
    moment: datetime,
) -> float:
    return points_while_not_appeared(
        statement_points_so_far(
            miner_probabilities,
            house_probabilities,
            NOT_WITHIN_HORIZON,
            days_passed(deadline_at, min(moment, question_end_at)),
        )
    )


def missing_answer_points(points_of_the_answers: Sequence[float]) -> float:
    return min(0.0, *points_of_the_answers)
