from decimal import Decimal

import pytest

from neurons.validator.utils.trading.payoff import market_liquidity, trade_payoff
from neurons.validator.utils.trading.position import margin, with_trade
from neurons.validator.utils.trading.tests.helpers import (
    OUTCOMES,
    UNIFORM,
    all_same,
    on_one_outcome,
)

SUBSIDY = Decimal(100)


def test_liquidity_of_a_uniform_opening():
    assert round(market_liquidity(SUBSIDY, UNIFORM), 2) == Decimal("29.12")


@pytest.mark.parametrize(
    ("chance", "expected_margin"),
    [("0.2", "5.54"), ("0.8", "45.91"), ("0.99", "133.15")],
)
def test_margin_of_a_first_trade_onto_one_outcome(chance, expected_margin):
    depth = market_liquidity(SUBSIDY, UNIFORM)
    payoff = trade_payoff(depth, UNIFORM, on_one_outcome(chance))

    assert round(margin(payoff, UNIFORM), 2) == Decimal(expected_margin)


def test_a_trade_pays_most_where_it_raised_the_price_most():
    depth = market_liquidity(SUBSIDY, UNIFORM)
    payoff = trade_payoff(depth, UNIFORM, on_one_outcome("0.8"))

    assert payoff[0] == max(payoff)
    assert payoff[0] > 0 > payoff[1]
    assert all_same(payoff[1:], [payoff[1]] * (OUTCOMES - 1))


def test_two_trades_in_a_row_pay_as_one_trade_to_the_last_price():
    depth = market_liquidity(SUBSIDY, UNIFORM)
    middle, last = on_one_outcome("0.3"), on_one_outcome("0.7")
    first = trade_payoff(depth, UNIFORM, middle)
    second = trade_payoff(depth, middle, last)
    direct = trade_payoff(depth, UNIFORM, last)

    assert all_same(with_trade(first, second), direct)


def test_no_price_can_pay_more_than_the_subsidy():
    opening = on_one_outcome("0.9")
    depth = market_liquidity(SUBSIDY, opening)
    lowest = opening.index(min(opening))
    certain = [Decimal("0.0001")] * OUTCOMES
    certain[lowest] = 1 - Decimal("0.0001") * (OUTCOMES - 1)

    assert max(trade_payoff(depth, opening, certain)) < SUBSIDY


def test_an_outcome_no_longer_open_pays_nothing():
    depth = market_liquidity(SUBSIDY, UNIFORM)
    before = [Decimal(0)] + [Decimal(1) / 30] * 30
    after = [Decimal(0)] + [Decimal("0.5")] + [Decimal("0.5") / 29] * 29

    assert trade_payoff(depth, before, after)[0] == 0
