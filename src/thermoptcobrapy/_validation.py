"""Parameter validation helpers shared across ThermOpt entry points."""

import math
from typing import Optional, Tuple

import numpy as np

from .exceptions import ThermOptValueError


def validate_positive_finite(value: float, name: str) -> float:
    """Return ``value`` as ``float``, raising if not a positive finite scalar.

    Parameters
    ----------
    value : float
        The scalar to check.
    name : str
        Parameter name used in error messages.

    Returns
    -------
    float
        The validated positive finite value.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ThermOptValueError(
            f"{name} must be a positive finite number, got {value!r}."
        )
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ThermOptValueError(
            f"{name} must be a positive finite number, got {value!r}."
        )
    return out


def validate_nonnegative_finite(value: float, name: str) -> float:
    """Return ``value`` as ``float``, raising if negative or non-finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ThermOptValueError(
            f"{name} must be a non-negative finite number, got {value!r}."
        )
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ThermOptValueError(
            f"{name} must be a non-negative finite number, got {value!r}."
        )
    return out


def validate_time_limit(
    time_limit: Optional[float],
    max_time_limit: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Validate optional ``time_limit`` and ``max_time_limit`` parameters."""
    limit = (
        validate_positive_finite(time_limit, "time_limit")
        if time_limit is not None
        else None
    )
    if max_time_limit is None:
        return limit, None
    ceiling = validate_positive_finite(max_time_limit, "max_time_limit")
    if limit is not None and ceiling < limit:
        raise ThermOptValueError(
            f"max_time_limit ({ceiling:g}) must be at least time_limit ({limit:g})."
        )
    return limit, ceiling
