"""Geometric primitives for the normalized equilateral forest."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _point2(value: Sequence[float], name: str = "point") -> np.ndarray:
    """Convert a finite 2D point to a float array."""
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must be a finite 2D point")
    return point


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    """Return the scalar 2D cross product."""
    return float(a[0] * b[1] - a[1] * b[0])


def equilateral_triangle(side: float = 1.0) -> np.ndarray:
    """Return vertices A, B, C of an equilateral triangle.

    The base is horizontal, A=(0, 0), B=(side, 0), and C is above it.
    """
    try:
        side = float(side)
    except (TypeError, ValueError) as exc:
        raise ValueError("side must be a finite positive number") from exc

    if not math.isfinite(side) or side <= 0.0:
        raise ValueError("side must be a finite positive number")

    return np.array(
        [
            [0.0, 0.0],
            [side, 0.0],
            [side / 2.0, side * math.sqrt(3.0) / 2.0],
        ],
        dtype=float,
    )


def point_in_triangle(
    point: Sequence[float],
    triangle: Sequence[Sequence[float]],
    *,
    include_boundary: bool = True,
) -> bool:
    """Check whether point lies in a non-degenerate triangle."""
    p = _point2(point)
    vertices = np.asarray(triangle, dtype=float)

    if vertices.shape != (3, 2) or not np.all(np.isfinite(vertices)):
        raise ValueError("triangle must contain exactly three finite 2D vertices")

    edges = np.roll(vertices, -1, axis=0) - vertices
    scale = max(1.0, float(np.max(np.linalg.norm(edges, axis=1))))
    tolerance = 1e-12 * scale * scale

    signed_area_twice = _cross2(vertices[1] - vertices[0], vertices[2] - vertices[0])
    if abs(signed_area_twice) <= tolerance:
        raise ValueError("triangle must have non-zero area")

    sides = [_cross2(edges[i], p - vertices[i]) for i in range(3)]

    if include_boundary:
        return all(value >= -tolerance for value in sides) or all(
            value <= tolerance for value in sides
        )

    return all(value > tolerance for value in sides) or all(
        value < -tolerance for value in sides
    )
