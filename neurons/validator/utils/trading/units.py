from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from neurons.validator.utils.trading.precision import precise

UNITS_PER_ALPHA = 10**9


# A lock rounds up and a result rounds down, so a pool is never short by a rounding.
@precise
def locked_units(margin: Decimal) -> int:
    return int((margin * UNITS_PER_ALPHA).to_integral_value(ROUND_CEILING))


@precise
def result_units(value: Decimal) -> int:
    return int((value * UNITS_PER_ALPHA).to_integral_value(ROUND_FLOOR))
