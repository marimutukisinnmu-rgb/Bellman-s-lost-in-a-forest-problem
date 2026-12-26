"""Tests for the theta convergence experiment."""
import math

import pytest

from experiments.triangle.convergence import scan_convergence


def test_convergence_returns_one_row_per_resolution():
    rows = scan_convergence(
        resolutions=(6, 12),
        angle_min_deg=238.0,
        angle_max_deg=240.0,
        angle_step_deg=0.5,
    )
    assert len(rows) == 2
    assert [int(row["resolution"]) for row in rows] == [6, 12]


def test_nested_position_grid_does_not_reduce_sampled_maximum():
    rows = scan_convergence(
        resolutions=(6, 12),
        angle_min_deg=238.0,
        angle_max_deg=240.0,
        angle_step_deg=0.5,
    )
    assert rows[1]["worst_distance"] >= rows[0]["worst_distance"] - 1e-12


def test_convergence_scan_returns_finite_distances():
    rows = scan_convergence(
        resolutions=(6, 12),
        angle_min_deg=238.0,
        angle_max_deg=240.0,
        angle_step_deg=0.5,
    )
    assert all(math.isfinite(row["worst_distance"]) for row in rows)


def test_invalid_resolutions_and_angle_ranges_are_rejected():
    with pytest.raises(ValueError):
        scan_convergence(resolutions=(12, 6))
    with pytest.raises(ValueError):
        scan_convergence(resolutions=(6,), angle_step_deg=0.0)
    with pytest.raises(ValueError):
        scan_convergence(
            resolutions=(6,),
            angle_min_deg=235.0,
            angle_max_deg=245.0,
            angle_step_deg=0.3,
        )
