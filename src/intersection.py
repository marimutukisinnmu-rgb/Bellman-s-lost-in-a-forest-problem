"""Robust 2D line-segment intersection helpers."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


_ABS_TOL = 1e-12


def _point2(value: Sequence[float], name: str) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must be a finite 2D point")
    return point


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _point_on_segment(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> bool:
    direction = end - start
    offset = point - start
    length = float(np.linalg.norm(direction))
    scale = max(1.0, length, float(np.linalg.norm(offset)))

    if length <= _ABS_TOL:
        return float(np.linalg.norm(offset)) <= _ABS_TOL * scale

    if abs(_cross2(direction, offset)) > _ABS_TOL * scale * length:
        return False

    projection = float(np.dot(offset, direction))
    length_squared = float(np.dot(direction, direction))
    tolerance = _ABS_TOL * max(1.0, length_squared)
    return -tolerance <= projection <= length_squared + tolerance


def segment_intersection(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    d: Sequence[float],
) -> float | None:
    """Return the earliest parameter t where a+t*(b-a) meets segment cd.

    Returns None for disjoint segments. Endpoint contact and collinear overlap
    count as intersections. For collinear overlap, the smallest t encountered
    while travelling from a to b is returned.
    """
    a = _point2(a, "a")
    b = _point2(b, "b")
    c = _point2(c, "c")
    d = _point2(d, "d")

    r = b - a
    s = d - c
    q_minus_p = c - a
    r_length_squared = float(np.dot(r, r))
    s_length = float(np.linalg.norm(s))

    if r_length_squared <= _ABS_TOL * _ABS_TOL:
        return 0.0 if _point_on_segment(a, c, d) else None

    denominator = _cross2(r, s)
    scale = max(1.0, float(np.linalg.norm(r)) * s_length)

    if abs(denominator) > _ABS_TOL * scale:
        t = _cross2(q_minus_p, s) / denominator
        u = _cross2(q_minus_p, r) / denominator
        if -_ABS_TOL <= t <= 1.0 + _ABS_TOL and -_ABS_TOL <= u <= 1.0 + _ABS_TOL:
            return min(1.0, max(0.0, float(t)))
        return None

    collinear_scale = max(1.0, float(np.linalg.norm(r)) * float(np.linalg.norm(q_minus_p)))
    if abs(_cross2(q_minus_p, r)) > _ABS_TOL * collinear_scale:
        return None

    t0 = float(np.dot(c - a, r) / r_length_squared)
    t1 = float(np.dot(d - a, r) / r_length_squared)
    overlap_start = max(0.0, min(t0, t1))
    overlap_end = min(1.0, max(t0, t1))

    if overlap_start <= overlap_end + _ABS_TOL:
        return min(1.0, max(0.0, overlap_start))
    return None
