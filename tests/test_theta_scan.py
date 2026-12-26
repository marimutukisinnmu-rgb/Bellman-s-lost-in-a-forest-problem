"""Tests for the theta-scan experiment helpers."""
import math

import pytest

from experiments.triangle.theta_scan import sample_interior_grid, scan_theta
from src.geometry import equilateral_triangle, point_in_triangle


def test_interior_grid_has_expected_number_of_points():
    points = sample_interior_grid(6)
    assert len(points) == (6 - 1) * (6 - 2) // 2


def test_interior_grid_points_are_strictly_inside_triangle():
    triangle = equilateral_triangle()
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
    assert max(row["worst_distance"] for row in records) <= 1.0 + 1e-10


def test_invalid_scan_parameters_are_rejected():
    with pytest.raises(ValueError):
        sample_interior_grid(2)
    with pytest.raises(ValueError):
        scan_theta(resolution=5, theta_steps=0)
