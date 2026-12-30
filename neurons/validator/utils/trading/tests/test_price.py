from decimal import Decimal

from neurons.validator.utils.trading.payoff import market_liquidity, trade_payoff
from neurons.validator.utils.trading.price import (
    LOWEST_CHANCE,
    opening_price,
    proposed_price,
    without_day,
)
from neurons.validator.utils.trading.tests.helpers import OUTCOMES, UNIFORM, all_same, same


def test_shares_are_read_as_parts_of_their_total():
    shares = [Decimal(3)] + [Decimal(1)] * (OUTCOMES - 1)
    price = proposed_price(shares, UNIFORM, 0)

    assert same(sum(price), 1)
    assert price[0] > price[1]
    assert all_same(price[1:], [price[1]] * (OUTCOMES - 1))


def test_an_outcome_given_nothing_keeps_the_lowest_chance():
    shares = [Decimal(0)] * (OUTCOMES - 1) + [Decimal(1)]
    price = proposed_price(shares, UNIFORM, 0)

    assert same(price[0], LOWEST_CHANCE)
    assert same(sum(price), 1)


def test_a_proposal_cannot_reopen_a_passed_day():
    current = without_day(UNIFORM, 1)
    price = proposed_price([Decimal(1)] * OUTCOMES, current, 0)

    assert price[0] == 0
    assert same(sum(price), 1)


def test_a_passed_day_is_removed_and_the_rest_keeps_its_proportions():
    price = [Decimal("0.4"), Decimal("0.2")] + [Decimal("0.4") / 29] * 29
    after = without_day(price, 1)

    assert after[0] == 0
    assert same(sum(after), 1)
    assert same(after[1] / after[2], price[1] / price[2])


def test_removing_a_passed_day_pays_the_same_on_every_day_left():
    depth = market_liquidity(Decimal(100), UNIFORM)
    payoff = trade_payoff(depth, UNIFORM, without_day(UNIFORM, 1))

    assert payoff[0] == 0
    assert payoff[1] > 0
    assert all_same(payoff[1:], [payoff[1]] * (OUTCOMES - 1))


def test_a_market_opens_at_the_curve_it_is_given_when_all_30_days_are_open():
    curve = [Decimal("0.02")] * 30 + [Decimal("0.4")]
    price = opening_price(curve, 30)

    assert same(sum(price), 1)
    assert all_same(price[:30], [price[0]] * 30)
    assert price[30] > price[0] > LOWEST_CHANCE


def test_a_day_the_curve_gives_nothing_still_opens_at_the_lowest_chance():
    curve = [Decimal(0)] + [Decimal("0.02")] * 29 + [Decimal("0.42")]
    price = opening_price(curve, 30)

    assert same(price[0], LOWEST_CHANCE)
    assert same(sum(price), 1)


def test_days_past_the_end_are_closed_and_their_chance_goes_to_not_by_the_end():
    curve = [Decimal("0.02")] * 30 + [Decimal("0.4")]
    whole = opening_price(curve, 30)
    short = opening_price(curve, 12)

    assert all(chance > 0 for chance in short[:12])
    assert short[12:30] == [Decimal(0)] * 18
    assert same(sum(short), 1)
    assert short[30] > whole[30]


def test_a_passed_day_keeps_its_chance_and_the_rest_is_spread_over_the_open_days():
    price = [Decimal("0.3"), Decimal("0.1")] + [Decimal("0.6") / 29] * 29
    shares = [Decimal(5)] * 2 + [Decimal(0)] * 28 + [Decimal(1)]
    after = proposed_price(shares, price, 2)

    assert after[:2] == price[:2]
    assert same(sum(after), 1)
    assert same(sum(after[2:]), Decimal("0.6"))
    assert after[30] == max(after[2:])
    assert same(after[2], Decimal("0.6") * LOWEST_CHANCE)


def test_a_trade_pays_nothing_on_a_passed_day():
    depth = market_liquidity(Decimal(100), UNIFORM)
    after = proposed_price([Decimal(1)] * 30 + [Decimal(9)], UNIFORM, 3)
    payoff = trade_payoff(depth, UNIFORM, after)

    assert payoff[:3] == [Decimal(0)] * 3
    assert payoff[30] > 0 > payoff[3]
