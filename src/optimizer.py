"""Finite-sample worst-case aggregation utilities."""
from __future__ import annotations

import math
from collections.abc import Iterable


def worst_case_distance(distances: Iterable[float | None]) -> float:
    """Return the sampled worst-case escape distance.

    None means that the candidate path failed to reach the forest boundary for
    that sampled initial pose. Since a worst-case escape strategy must succeed
    for every allowed initial pose, even one such sample makes the worst-case
    distance infinite.

    This evaluates only the supplied finite sample. It is not a continuous
    minimax bound or a mathematical optimality proof.
    """
    values = list(distances)
    if not values:
        raise ValueError("distances must not be empty")

    if any(value is None for value in values):
        return math.inf

    successful: list[float] = []
    for value in values:
        number = float(value)
        if math.isnan(number) or number < 0.0:
            raise ValueError("distances must be non-negative numbers")
        successful.append(number)

    return max(successful)
