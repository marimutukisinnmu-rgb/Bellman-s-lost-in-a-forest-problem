"""Heading-angle normalization and 2D rotations."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def normalize_angle(theta: float) -> float:
    """Normalize an angle in radians to the half-open interval [0, 2*pi)."""
    try:
        theta = float(theta)
    except (TypeError, ValueError) as exc:
        raise ValueError("theta must be a finite angle in radians") from exc

    if not math.isfinite(theta):
        raise ValueError("theta must be a finite angle in radians")

    result = theta % (2.0 * math.pi)
    if math.isclose(result, 2.0 * math.pi, rel_tol=0.0, abs_tol=1e-15):
        return 0.0
    return result


def rotate_point(point: Sequence[float], theta: float) -> np.ndarray:
    """Rotate a 2D point counterclockwise by theta radians around the origin."""
    vector = np.asarray(point, dtype=float)
    if vector.shape != (2,) or not np.all(np.isfinite(vector)):
        raise ValueError("point must be a finite 2D point")

    try:
        theta = float(theta)
    except (TypeError, ValueError) as exc:
        raise ValueError("theta must be a finite angle in radians") from exc

    if not math.isfinite(theta):
        raise ValueError("theta must be a finite angle in radians")

    cosine = math.cos(theta)
    sine = math.sin(theta)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=float)
    return rotation @ vector
