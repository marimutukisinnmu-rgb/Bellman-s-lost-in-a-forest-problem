"""First-boundary-contact distance for a prescribed local path."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .geometry import point_in_triangle
from .intersection import segment_intersection
from .theta import rotate_point


def first_exit_distance(
    path: Sequence[Sequence[float]],
    start: Sequence[float],
    theta: float,
    triangle: Sequence[Sequence[float]],
) -> float | None:
    """Return distance to the first forest-boundary contact.

    path is a polyline in the traveller's local coordinate system and must
    start at (0, 0). start is the initial point in world coordinates. theta is
    the counterclockwise local-to-world rotation, measured in radians.

    Returns 0 when start is already on the boundary, None when the finite path
    ends without reaching the boundary, and raises ValueError when start is
    outside the triangle or an argument is invalid.
    """
    points = np.asarray(path, dtype=float)
    origin = np.asarray(start, dtype=float)
    vertices = np.asarray(triangle, dtype=float)

    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) == 0:
        raise ValueError("path must be a non-empty sequence of 2D points")
    if not np.all(np.isfinite(points)):
        raise ValueError("path must contain only finite coordinates")
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError("start must be a finite 2D point")
    try:
        theta = float(theta)
    except (TypeError, ValueError) as exc:
        raise ValueError("theta must be finite") from exc
    if not math.isfinite(theta):
        raise ValueError("theta must be finite")
    if vertices.shape != (3, 2) or not np.all(np.isfinite(vertices)):
        raise ValueError("triangle must contain exactly three finite 2D vertices")

    if not np.allclose(points[0], (0.0, 0.0), atol=1e-12, rtol=0.0):
        raise ValueError("path must start at local origin (0, 0)")

    if not point_in_triangle(origin, vertices, include_boundary=True):
        raise ValueError("start must lie inside or on the triangle")

    if not point_in_triangle(origin, vertices, include_boundary=False):
        return 0.0

    world_points = np.array(
        [origin + rotate_point(point, theta) for point in points],
        dtype=float,
    )

    travelled = 0.0
    for index in range(len(world_points) - 1):
        a = world_points[index]
        b = world_points[index + 1]
        segment_length = float(np.linalg.norm(b - a))

        earliest_t: float | None = None
        for edge_index in range(3):
            c = vertices[edge_index]
            d = vertices[(edge_index + 1) % 3]
            t = segment_intersection(a, b, c, d)
            if t is not None and (earliest_t is None or t < earliest_t):
                earliest_t = t

        if earliest_t is not None:
            return travelled + earliest_t * segment_length

        travelled += segment_length

    return None
