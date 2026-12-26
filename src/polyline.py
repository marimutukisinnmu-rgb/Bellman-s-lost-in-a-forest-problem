"""Continuous-pose evaluation for piecewise-linear search paths.

For a fixed heading, a translated path prefix fits in a convex triangle iff
three support-function half-planes have a common point. The support functions
are maxima of sinusoidal terms. Their active vertices change only at a finite
set of analytically computable angles, so feasibility over the full heading
circle can be checked interval by interval without sampling initial positions
or heading angles.

The remaining one-dimensional path-distance threshold is found by bisection.
All results are numerical (floating-point arithmetic and finite bisection).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

import numpy as np


_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class PolylineEvaluation:
    """Worst-case first-exit evaluation for one finite polyline."""

    guaranteed: bool
    worst_case_distance: float
    total_length: float
    witness_theta: float | None
    witness_start: tuple[float, float] | None


@dataclass(frozen=True)
class _TriangleConstraints:
    vertices: np.ndarray
    normals: np.ndarray
    bounds: np.ndarray
    pairs: tuple[tuple[int, int, int, float, float], ...]
    scale: float


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _validated_triangle_constraints(
    triangle: Sequence[Sequence[float]],
) -> _TriangleConstraints:
    vertices = np.asarray(triangle, dtype=float)
    if vertices.shape != (3, 2) or not np.all(np.isfinite(vertices)):
        raise ValueError("triangle must contain exactly three finite 2D vertices")

    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    scale = max(1.0, float(np.max(lengths)))
    signed_area_twice = _cross2(vertices[1] - vertices[0], vertices[2] - vertices[0])
    if abs(signed_area_twice) <= 1e-12 * scale * scale:
        raise ValueError("triangle must have non-zero area")

    if signed_area_twice > 0.0:
        normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    else:
        normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    normals = normals / np.linalg.norm(normals, axis=1)[:, None]
    bounds = np.sum(normals * vertices, axis=1)

    pairs: list[tuple[int, int, int, float, float]] = []
    for i in range(3):
        for j in range(i + 1, 3):
            k = 3 - i - j
            matrix = np.vstack((normals[i], normals[j]))
            alpha, beta = np.linalg.solve(matrix.T, normals[k])
            pairs.append((i, j, k, float(alpha), float(beta)))

    return _TriangleConstraints(
        vertices=vertices,
        normals=normals,
        bounds=bounds,
        pairs=tuple(pairs),
        scale=scale,
    )


def _validated_path(path: Sequence[Sequence[float]]) -> np.ndarray:
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 2:
        raise ValueError("path must contain at least two 2D points")
    if not np.all(np.isfinite(points)):
        raise ValueError("path must contain only finite coordinates")
    if not np.allclose(points[0], (0.0, 0.0), atol=1e-12, rtol=0.0):
        raise ValueError("path must start at local origin (0, 0)")
    return points


def polyline_length(path: Sequence[Sequence[float]]) -> float:
    """Return the Euclidean length of a local-coordinate polyline."""
    points = _validated_path(path)
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def polyline_prefix(
    path: Sequence[Sequence[float]],
    distance: float,
) -> np.ndarray:
    """Return the vertices of the path prefix ending at arc length distance."""
    points = _validated_path(path)
    if not math.isfinite(float(distance)) or distance < 0.0:
        raise ValueError("distance must be a finite non-negative number")

    segment_vectors = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    total = float(np.sum(segment_lengths))
    remaining = min(float(distance), total)

    result = [points[0].copy()]
    for index, segment_length in enumerate(segment_lengths):
        if segment_length <= 1e-14:
            continue

        if remaining >= segment_length - 1e-13:
            result.append(points[index + 1].copy())
            remaining = max(0.0, remaining - segment_length)
            continue

        if remaining > 1e-13:
            fraction = remaining / segment_length
            endpoint = points[index] + fraction * segment_vectors[index]
            result.append(endpoint)
        break

    compact = [result[0]]
    for point in result[1:]:
        if float(np.linalg.norm(point - compact[-1])) > 1e-13:
            compact.append(point)
    return np.asarray(compact, dtype=float)


def _support_coefficients(
    normal: np.ndarray,
    point: np.ndarray,
) -> tuple[float, float]:
    """A, B such that normal dot R(theta) point = A*cos + B*sin."""
    a = float(normal[0] * point[0] + normal[1] * point[1])
    b = float(-normal[0] * point[1] + normal[1] * point[0])
    return a, b


def _angle_intervals(
    points: np.ndarray,
    normals: np.ndarray,
) -> list[tuple[float, float]]:
    """Partition [0, 2*pi] where every edge has a fixed support vertex."""
    breakpoints = [0.0, _TWO_PI]

    for normal in normals:
        for first in range(len(points)):
            for second in range(first + 1, len(points)):
                difference = points[first] - points[second]
                a, b = _support_coefficients(normal, difference)
                if math.hypot(a, b) <= 1e-14:
                    continue

                root = math.atan2(-a, b) % _TWO_PI
                other_root = (root + math.pi) % _TWO_PI
                for value in (root, other_root):
                    if 1e-11 < value < _TWO_PI - 1e-11:
                        breakpoints.append(value)

    breakpoints.sort()
    unique: list[float] = []
    for value in breakpoints:
        if not unique or value - unique[-1] > 1e-10:
            unique.append(value)

    if unique[-1] < _TWO_PI - 1e-12:
        unique.append(_TWO_PI)

    return [
        (low, high)
        for low, high in zip(unique[:-1], unique[1:])
        if high - low > 1e-13
    ]


def _minimum_trigonometric_value(
    a: float,
    b: float,
    constant: float,
    low: float,
    high: float,
) -> tuple[float, float]:
    """Return min and a minimizing angle for c+a*cos(t)+b*sin(t)."""
    def value(theta: float) -> float:
        return constant + a * math.cos(theta) + b * math.sin(theta)

    candidates = [
        (low, value(low)),
        (high, value(high)),
    ]

    minimum_angle = (math.atan2(b, a) + math.pi) % _TWO_PI
    if low - 1e-12 <= minimum_angle <= high + 1e-12:
        minimum_angle = min(high, max(low, minimum_angle))
        candidates.append((minimum_angle, value(minimum_angle)))

    best_angle, best_value = min(candidates, key=lambda item: item[1])
    return best_value, best_angle


def _translation_at_angle(
    points: np.ndarray,
    constraints: _TriangleConstraints,
    theta: float,
    clearance: float,
) -> tuple[float, float] | None:
    cosine = math.cos(theta)
    sine = math.sin(theta)
    support = np.empty(3, dtype=float)

    for index, normal in enumerate(constraints.normals):
        values = []
        for point in points:
            a, b = _support_coefficients(normal, point)
            values.append(a * cosine + b * sine)
        support[index] = max(values)

    limits = constraints.bounds - support - clearance
    tolerance = 1e-10 * constraints.scale

    for i, j, _k, _alpha, _beta in constraints.pairs:
        matrix = np.vstack((constraints.normals[i], constraints.normals[j]))
        try:
            candidate = np.linalg.solve(matrix, np.array([limits[i], limits[j]]))
        except np.linalg.LinAlgError:
            continue

        if np.all(constraints.normals @ candidate <= limits + tolerance):
            return float(candidate[0]), float(candidate[1])

    return None


def has_translated_containment(
    path_prefix: Sequence[Sequence[float]],
    triangle: Sequence[Sequence[float]],
    *,
    clearance: float = 1e-10,
    return_witness: bool = False,
) -> bool | tuple[bool, float | None, tuple[float, float] | None]:
    """Check if a path prefix fits for some translation and any heading.

    The unknown initial position is eliminated by intersecting three support
    half-planes. Heading is covered continuously by analytic angle intervals.
    """
    points = np.asarray(path_prefix, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) == 0:
        raise ValueError("path_prefix must be a non-empty sequence of 2D points")
    if not np.all(np.isfinite(points)):
        raise ValueError("path_prefix must contain only finite coordinates")
    if not math.isfinite(float(clearance)) or clearance < 0.0:
        raise ValueError("clearance must be finite and non-negative")

    constraints = _validated_triangle_constraints(triangle)
    margin = float(clearance) * constraints.scale
    tolerance = 1e-11 * constraints.scale
    intervals = _angle_intervals(points, constraints.normals)
    base_limits = constraints.bounds - margin

    for low, high in intervals:
        midpoint = (low + high) / 2.0
        cosine = math.cos(midpoint)
        sine = math.sin(midpoint)
        active_coefficients: list[tuple[float, float]] = []

        for normal in constraints.normals:
            candidates = []
            for point in points:
                a, b = _support_coefficients(normal, point)
                candidates.append(a * cosine + b * sine)
            active_point = points[int(np.argmax(candidates))]
            active_coefficients.append(_support_coefficients(normal, active_point))

        for i, j, k, alpha, beta in constraints.pairs:
            ai, bi = active_coefficients[i]
            aj, bj = active_coefficients[j]
            ak, bk = active_coefficients[k]

            constant = alpha * base_limits[i] + beta * base_limits[j] - base_limits[k]
            cosine_coefficient = -alpha * ai - beta * aj + ak
            sine_coefficient = -alpha * bi - beta * bj + bk

            minimum, witness_theta = _minimum_trigonometric_value(
                cosine_coefficient,
                sine_coefficient,
                constant,
                low,
                high,
            )

            if minimum <= tolerance:
                if not return_witness:
                    return True
                witness_start = _translation_at_angle(
                    points, constraints, witness_theta, margin
                )
                if witness_start is not None:
                    return True, witness_theta, witness_start

    if return_witness:
        return False, None, None
    return False


def evaluate_polyline_worst_case(
    path: Sequence[Sequence[float]],
    triangle: Sequence[Sequence[float]],
    *,
    bisection_iterations: int = 45,
    clearance: float = 1e-10,
) -> PolylineEvaluation:
    """Evaluate a polyline against continuous initial positions and headings.

    For each path-prefix length s, containment means that some initial
    translation and rotation keeps the path prefix strictly inside the
    triangle. Bisection finds the largest such s, which is the supremum of
    first-boundary-contact distances.

    If the complete finite path can still fit in the triangle, no escape
    guarantee exists within that path and the reported distance is infinity.
    """
    points = _validated_path(path)
    constraints = _validated_triangle_constraints(triangle)

    if isinstance(bisection_iterations, bool) or not isinstance(bisection_iterations, int):
        raise ValueError("bisection_iterations must be an integer")
    if bisection_iterations < 1:
        raise ValueError("bisection_iterations must be positive")
    if not math.isfinite(float(clearance)) or clearance < 0.0:
        raise ValueError("clearance must be finite and non-negative")

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total_length = float(np.sum(segment_lengths))
    if total_length <= 1e-14:
        return PolylineEvaluation(False, math.inf, total_length, None, None)

    if has_translated_containment(
        points, constraints.vertices, clearance=clearance
    ):
        return PolylineEvaluation(False, math.inf, total_length, None, None)

    low = 0.0
    high = total_length
    for _ in range(bisection_iterations):
        middle = (low + high) / 2.0
        prefix = polyline_prefix(points, middle)
        if has_translated_containment(
            prefix, constraints.vertices, clearance=clearance
        ):
            low = middle
        else:
            high = middle

    prefix = polyline_prefix(points, low)
    has_fit, theta, start = has_translated_containment(
        prefix,
        constraints.vertices,
        clearance=clearance,
        return_witness=True,
    )
    if not has_fit or theta is None or start is None:
        theta_value = None
        start_value = None
    else:
        theta_value = float(theta)
        start_value = (float(start[0]), float(start[1]))

    return PolylineEvaluation(
        guaranteed=True,
        worst_case_distance=float(low),
        total_length=total_length,
        witness_theta=theta_value,
        witness_start=start_value,
    )
