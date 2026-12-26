"""Tests for the vectorized theta scan on sharp scalene triangles."""
import math

import numpy as np
import pytest

from experiments.triangle.theta_scan import (
    _straight_ray_exit_distances,
    sample_interior_grid,
    scan_theta,
)
from src.escape import first_exit_distance
from src.geometry import scalene_triangle, point_in_triangle, triangle_diameter


def test_interior_grid_has_expected_number_of_points():
    points = sample_interior_grid(6)
    assert len(points) == (6 - 1) * (6 - 2) // 2


def test_interior_grid_points_are_strictly_inside_scalene_triangle():
    triangle = scalene_triangle()
    points = sample_interior_grid(8, triangle)
    assert len(points) > 0
    assert all(point_in_triangle(point, triangle, include_boundary=False) for point in points)


def test_theta_scan_returns_one_record_per_heading():
    records = scan_theta(resolution=6, theta_steps=12)
    assert len(records) == 12
    assert records[0]["theta_rad"] == pytest.approx(0.0)
    assert records[1]["theta_deg"] == pytest.approx(30.0)


def test_straight_ahead_strategy_exits_for_all_sampled_cases():
    records = scan_theta(resolution=6, theta_steps=12)
    assert all(math.isfinite(row["worst_distance"]) for row in records)


def test_sampled_straight_exit_distance_does_not_exceed_triangle_diameter():
    records = scan_theta(resolution=8, theta_steps=18)
    assert max(row["worst_distance"] for row in records) <= triangle_diameter(scalene_triangle()) + 1e-10


def test_invalid_scan_parameters_are_rejected():
    with pytest.raises(ValueError):
        sample_interior_grid(2)
    with pytest.raises(ValueError):
        scan_theta(resolution=5, theta_steps=0)


def test_vectorized_ray_distances_match_scalar_simulator():
    triangle = scalene_triangle()
    starts = sample_interior_grid(6, triangle)[:5]
    angles = np.array([0.0, 0.3, math.pi / 2.0, math.pi, 4.2])
    vectorized = _straight_ray_exit_distances(starts, angles, triangle)
    assert vectorized.shape == (len(starts), len(angles))

    for start_index, start in enumerate(starts):
        for angle_index, angle in enumerate(angles):
            scalar = first_exit_distance(
                [(0.0, 0.0), (3.0, 0.0)],
                start,
                float(angle),
                triangle,
            )
            assert scalar is not None
            assert vectorized[start_index, angle_index] == pytest.approx(scalar, abs=1e-10)


def test_vectorized_distances_are_periodic_in_heading():
    triangle = scalene_triangle()
    starts = sample_interior_grid(5, triangle)
    angles = np.array([0.0, 0.5, 1.7])
    baseline = _straight_ray_exit_distances(starts, angles, triangle)
    rotated = _straight_ray_exit_distances(starts, angles + 2.0 * math.pi, triangle)
    np.testing.assert_allclose(rotated, baseline, atol=1e-12, rtol=1e-12)


def test_full_theta_scan_uses_custom_scalene_triangle():
    triangle = scalene_triangle(0.2, 0.9)
    rows = scan_theta(resolution=5, theta_steps=9, triangle=triangle)
    assert len(rows) == 9
    assert max(row["worst_distance"] for row in rows) <= triangle_diameter(triangle) + 1e-10
