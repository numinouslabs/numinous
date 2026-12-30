from decimal import Decimal

from neurons.validator.utils.trading.payoff import market_liquidity, trade_payoff
from neurons.validator.utils.trading.position import exit_price, exit_value, margin, with_trade
from neurons.validator.utils.trading.tests.helpers import (
    OUTCOMES,
    UNIFORM,
    all_same,
    on_one_outcome,
    same,
)

DEPTH = market_liquidity(Decimal(100), UNIFORM)
NOTHING_HELD = [Decimal(0)] * OUTCOMES


def test_a_position_that_cannot_lose_needs_no_margin():
    assert margin([Decimal(3)] * OUTCOMES, UNIFORM) == 0


def test_margin_ignores_outcomes_no_longer_open():
    position = [Decimal(-50)] + [Decimal(-2)] * (OUTCOMES - 1)
    price = [Decimal(0)] + [Decimal(1) / 30] * 30

    assert margin(position, price) == 2


def test_going_back_to_the_price_before_leaves_nothing_held():
    moved = on_one_outcome("0.6")
    position = with_trade(NOTHING_HELD, trade_payoff(DEPTH, UNIFORM, moved))
    position = with_trade(position, trade_payoff(DEPTH, moved, UNIFORM))

    assert all_same(position, NOTHING_HELD)


def test_exit_with_no_trade_in_between_returns_to_the_price_before():
    moved = on_one_outcome("0.6")
    position = trade_payoff(DEPTH, UNIFORM, moved)

    assert all_same(exit_price(DEPTH, position, moved, 0), UNIFORM)
    assert same(exit_value(DEPTH, position, moved, 0), 0)


def test_exit_leaves_the_same_value_on_every_outcome():
    moved = on_one_outcome("0.6")
    position = trade_payoff(DEPTH, UNIFORM, moved)
    later = on_one_outcome("0.9")
    closing = trade_payoff(DEPTH, later, exit_price(DEPTH, position, later, 0))
    closed = with_trade(position, closing)
    value = exit_value(DEPTH, position, later, 0)

    assert all_same(closed, [value] * OUTCOMES)


def test_exit_gains_when_the_price_went_further_the_same_way():
    position = trade_payoff(DEPTH, UNIFORM, on_one_outcome("0.6"))

    assert exit_value(DEPTH, position, on_one_outcome("0.9"), 0) > 0


def test_exit_loses_at_most_the_margin_when_the_price_went_against():
    position = trade_payoff(DEPTH, UNIFORM, on_one_outcome("0.6"))
    against = on_one_outcome("0.9", outcome=5)
    value = exit_value(DEPTH, position, against, 0)

    assert -margin(position, against) < value < 0


def test_an_exit_leaves_passed_days_alone_and_evens_out_the_open_ones():
    moved = on_one_outcome("0.6", outcome=10)
    position = trade_payoff(DEPTH, UNIFORM, moved)
    later = on_one_outcome("0.8", outcome=10)
    closing_price = exit_price(DEPTH, position, later, 3)
    closed = with_trade(position, trade_payoff(DEPTH, later, closing_price))
    value = exit_value(DEPTH, position, later, 3)

    assert closing_price[:3] == later[:3]
    assert same(sum(closing_price), 1)
    assert all_same(closed[3:], [value] * (OUTCOMES - 3))
    assert all_same(closed[:3], position[:3])
