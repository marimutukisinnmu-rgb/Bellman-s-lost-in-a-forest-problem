"""Geometry helpers for arbitrary triangular forests."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _point2(value: Sequence[float], name: str = "point") -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} must be a finite 2D point")
    return point


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _validated_triangle(triangle: Sequence[Sequence[float]]) -> np.ndarray:
    vertices = np.asarray(triangle, dtype=float)
    if vertices.shape != (3, 2) or not np.all(np.isfinite(vertices)):
        raise ValueError("triangle must contain exactly three finite 2D vertices")
    edges = np.roll(vertices, -1, axis=0) - vertices
    scale = max(1.0, float(np.max(np.linalg.norm(edges, axis=1))))
    area_twice = abs(_cross2(vertices[1] - vertices[0], vertices[2] - vertices[0]))
    if area_twice <= 1e-12 * scale * scale:
        raise ValueError("triangle must have non-zero area")
    return vertices


def equilateral_triangle(side: float = 1.0) -> np.ndarray:
    """Return an equilateral triangle with horizontal base and given side."""
    try:
        side = float(side)
    except (TypeError, ValueError) as exc:
        raise ValueError("side must be a finite positive number") from exc
    if not math.isfinite(side) or side <= 0.0:
        raise ValueError("side must be a finite positive number")
    return np.array(
        [[0.0, 0.0], [side, 0.0], [side / 2.0, side * math.sqrt(3.0) / 2.0]],
        dtype=float,
    )


def scalene_triangle(apex_x: float = 0.35, apex_y: float = 0.8) -> np.ndarray:
    """Return a scalene triangle with A=(0,0), B=(1,0), C=(apex_x,apex_y).

    The base AB is normalized to length 1. The apex must be above the base,
    and the three side lengths must be pairwise distinct. Pass other apex
    coordinates to investigate other scalene triangle shapes.
    """
    try:
        apex_x = float(apex_x)
        apex_y = float(apex_y)
    except (TypeError, ValueError) as exc:
        raise ValueError("apex coordinates must be finite numbers") from exc
    if not math.isfinite(apex_x) or not math.isfinite(apex_y) or apex_y <= 0.0:
        raise ValueError("apex coordinates must be finite and apex_y must be positive")

    triangle = np.array([[0.0, 0.0], [1.0, 0.0], [apex_x, apex_y]], dtype=float)
    lengths = triangle_side_lengths(triangle)
    for i in range(3):
        for j in range(i + 1, 3):
            if math.isclose(
                float(lengths[i]), float(lengths[j]), rel_tol=1e-10, abs_tol=1e-12
            ):
                raise ValueError("apex coordinates produce an isosceles, not scalene, triangle")
    return triangle


def triangle_side_lengths(triangle: Sequence[Sequence[float]]) -> np.ndarray:
    """Return side lengths in vertex order: AB, BC, CA."""
    vertices = _validated_triangle(triangle)
    edges = np.roll(vertices, -1, axis=0) - vertices
    return np.linalg.norm(edges, axis=1)


def triangle_angles(triangle: Sequence[Sequence[float]]) -> np.ndarray:
    """Return interior angles at A, B, C in radians."""
    vertices = _validated_triangle(triangle)
    angles = []
    for index in range(3):
        current = vertices[index]
        vector1 = vertices[(index + 1) % 3] - current
        vector2 = vertices[(index + 2) % 3] - current
        cosine = float(np.dot(vector1, vector2)) / (
            float(np.linalg.norm(vector1)) * float(np.linalg.norm(vector2))
        )
        angles.append(math.acos(max(-1.0, min(1.0, cosine))))
    return np.asarray(angles, dtype=float)


def triangle_diameter(triangle: Sequence[Sequence[float]]) -> float:
    """Return the triangle diameter (its longest side length)."""
    return float(np.max(triangle_side_lengths(triangle)))


def point_in_triangle(
    point: Sequence[float],
    triangle: Sequence[Sequence[float]],
    *,
    include_boundary: bool = True,
) -> bool:
    """Check whether point lies in a non-degenerate triangle."""
    p = _point2(point)
    vertices = _validated_triangle(triangle)
    edges = np.roll(vertices, -1, axis=0) - vertices
    scale = max(1.0, float(np.max(np.linalg.norm(edges, axis=1))))
    tolerance = 1e-12 * scale * scale
    sides = [_cross2(edges[i], p - vertices[i]) for i in range(3)]
    if include_boundary:
        return all(value >= -tolerance for value in sides) or all(
            value <= tolerance for value in sides
        )
    return all(value > tolerance for value in sides) or all(
        value < -tolerance for value in sides
    )
