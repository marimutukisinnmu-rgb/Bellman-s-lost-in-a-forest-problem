"""Finite-sample worst-case aggregation utilities."""
from __future__ import annotations

import math
from collections.abc import Iterable


def worst_case_distance(distances: Iterable[float | None]) -> float:
    """Return the largest successful distance in a finite sample.

    None means a particular finite test path did not reach the boundary. Such
    samples are omitted when at least one successful escape is present. If
    every sample is None, return infinity. This is not a continuous minimax
    proof; it only evaluates the values supplied by the caller.
    """
    values = list(distances)
    if not values:
        raise ValueError("distances must not be empty")

    successful: list[float] = []
    for value in values:
        if value is None:
            continue
        number = float(value)
        if math.isnan(number) or number < 0.0:
            raise ValueError("distances must be non-negative numbers or None")
        successful.append(number)

    if not successful:
        return math.inf
    return max(successful)
