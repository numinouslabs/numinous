from decimal import Decimal

from neurons.validator.utils.trading.units import locked_units, result_units


def test_a_lock_rounds_up():
    assert locked_units(Decimal("5.5430000001")) == 5_543_000_001
    assert locked_units(Decimal("5.54300000001")) == 5_543_000_001


def test_a_gain_rounds_down_and_a_loss_rounds_away_from_zero():
    assert result_units(Decimal("1.9999999999")) == 1_999_999_999
    assert result_units(Decimal("-1.0000000001")) == -1_000_000_001


def test_whole_units_are_not_changed():
    assert locked_units(Decimal("2")) == 2_000_000_000
    assert result_units(Decimal("-2")) == -2_000_000_000
