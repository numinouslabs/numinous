from datetime import datetime, timedelta, timezone

import pytest

from neurons.validator.utils.common.closed_question_scoring import (
    closed_answer_points,
    closed_answer_points_while_waiting,
    missing_answer_points,
)
from neurons.validator.utils.common.distribution_scoring import statement_points

DEADLINE = datetime(2026, 12, 15, tzinfo=timezone.utc)
THIRTY_DAYS = DEADLINE + timedelta(days=30)
EARLY = [0.2, 0.5, 0.1] + [0.0] * 27 + [0.2]
NEVER = [0.0] * 30 + [1.0]
HOUSE = [0.05, 0.05, 0.05] + [0.0] * 27 + [0.85]


def test_a_question_asked_for_its_whole_30_days_is_scored_as_an_open_statement():
    appeared = DEADLINE + timedelta(days=1, hours=5)

    assert closed_answer_points(EARLY, HOUSE, DEADLINE, THIRTY_DAYS, appeared) == pytest.approx(
        statement_points(EARLY, HOUSE, 2)
    )
    assert closed_answer_points(NEVER, HOUSE, DEADLINE, THIRTY_DAYS, None) == pytest.approx(
        statement_points(NEVER, HOUSE, 31)
    )


def test_a_question_asked_again_later_is_scored_on_the_days_it_has_left():
    ends_in_two_days = DEADLINE + timedelta(days=2)
    house_errors = 0.05**2 + 0.1**2
    early_errors = 0.2**2 + 0.7**2

    assert closed_answer_points(NEVER, HOUSE, DEADLINE, ends_in_two_days, None) == pytest.approx(
        house_errors / 30
    )
    assert closed_answer_points(EARLY, HOUSE, DEADLINE, ends_in_two_days, None) == pytest.approx(
        (house_errors - early_errors) / 30
    )


def test_an_act_on_its_first_day_counts_from_that_day():
    appeared = DEADLINE + timedelta(hours=3)
    ends_in_two_days = DEADLINE + timedelta(days=2)
    house_errors = 0.95**2 + 0.9**2
    early_errors = 0.8**2 + 0.3**2

    assert closed_answer_points(
        EARLY, HOUSE, DEADLINE, ends_in_two_days, appeared
    ) == pytest.approx((house_errors - early_errors) / 30)


def test_while_waiting_an_answer_loses_on_the_days_passed_and_never_earns():
    after_two_days = DEADLINE + timedelta(days=2, hours=3)
    house_errors = 0.05**2 + 0.1**2
    early_errors = 0.2**2 + 0.7**2

    assert closed_answer_points_while_waiting(
        EARLY, HOUSE, DEADLINE, THIRTY_DAYS, after_two_days
    ) == pytest.approx((house_errors - early_errors) / 30)
    assert (
        closed_answer_points_while_waiting(NEVER, HOUSE, DEADLINE, THIRTY_DAYS, after_two_days)
        == 0.0
    )
    assert closed_answer_points_while_waiting(EARLY, HOUSE, DEADLINE, THIRTY_DAYS, DEADLINE) == 0.0


def test_while_waiting_no_day_after_the_end_of_the_question_counts():
    ends_in_two_days = DEADLINE + timedelta(days=2)

    assert closed_answer_points_while_waiting(
        EARLY, HOUSE, DEADLINE, ends_in_two_days, DEADLINE + timedelta(days=9)
    ) == closed_answer_points_while_waiting(
        EARLY, HOUSE, DEADLINE, ends_in_two_days, ends_in_two_days
    )


@pytest.mark.parametrize(
    "points_of_the_answers, points",
    [
        ([0.3, -0.2, -0.05], -0.2),
        ([-0.2], -0.2),
        ([0.3, 0.1], 0.0),
        ([0.0], 0.0),
    ],
)
def test_a_missing_answer_gets_the_worst_points_and_never_earns(
    points_of_the_answers: list[float], points: float
):
    assert missing_answer_points(points_of_the_answers) == points
