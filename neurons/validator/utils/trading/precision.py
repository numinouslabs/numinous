from collections.abc import Callable
from decimal import Context, localcontext
from functools import wraps
from typing import ParamSpec, TypeVar

Parameters = ParamSpec("Parameters")
Result = TypeVar("Result")

# Validators replay every trade and must reach the same digits on any machine,
# which floats and the platform's logarithm do not guarantee.
PRECISION = Context(prec=40)


def precise(
    function: Callable[Parameters, Result],
) -> Callable[Parameters, Result]:
    @wraps(function)
    def with_precision(*args: Parameters.args, **kwargs: Parameters.kwargs) -> Result:
        with localcontext(PRECISION):
            return function(*args, **kwargs)

    return with_precision
