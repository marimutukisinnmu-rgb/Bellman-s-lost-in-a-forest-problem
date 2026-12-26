"""Tests for continuous translation/heading evaluation of polylines."""
import math

import numpy as np
import pytest

from src.geometry import scalene_triangle, triangle_diameter
from src.escape import first_exit_distance
from src.polyline import (
    evaluate_polyline_worst_case,
    has_translated_containment,
    polyline_length,
    polyline_prefix,
)


TRIANGLE = scalene_triangle()


def test_polyline_length_uses_euclidean_segment_lengths():
    assert polyline_length([(0, 0), (3, 0), (3, 4)]) == pytest.approx(7.0)


def test_polyline_prefix_stops_inside_current_segment():
    prefix = polyline_prefix([(0, 0), (3, 0), (3, 4)], 5.0)
    np.testing.assert_allclose(prefix, [[0, 0], [3, 0], [3, 2]])


def test_short_straight_path_can_be_translated_inside_triangle():
    assert has_translated_containment([(0, 0), (0.2, 0)], TRIANGLE)


def test_path_longer_than_triangle_diameter_cannot_fit_for_any_heading():
    path = [(0.0, 0.0), (triangle_diameter(TRIANGLE) + 0.01, 0.0)]
    assert not has_translated_containment(path, TRIANGLE)


def test_straight_path_worst_case_equals_triangle_diameter():
    diameter = triangle_diameter(TRIANGLE)
    path = [(0.0, 0.0), (diameter + 0.05, 0.0)]
    result = evaluate_polyline_worst_case(path, TRIANGLE, bisection_iterations=42)
    assert result.guaranteed
    assert result.worst_case_distance == pytest.approx(diameter, abs=2e-8)


def test_finite_path_that_fits_is_not_an_escape_strategy():
    result = evaluate_polyline_worst_case([(0, 0), (0.2, 0)], TRIANGLE)
    assert not result.guaranteed
    assert math.isinf(result.worst_case_distance)


def test_candidate_three_segment_path_beats_straight_baseline():
    path = [
        [0.0, 0.0],
        [1.00000008, 0.0],
        [0.22582248, 1.35696530],
        [-1.98966377, 0.47819383],
    ]
    result = evaluate_polyline_worst_case(path, TRIANGLE, bisection_iterations=42)
    assert result.guaranteed
    assert result.worst_case_distance < 2.01
    assert result.worst_case_distance < triangle_diameter(TRIANGLE)
    assert result.witness_theta is not None
    assert result.witness_start is not None


@pytest.mark.parametrize(
    "path",
    [
        [],
        [(1, 0), (2, 0)],
        [(0, 0), (float("nan"), 1)],
        [(0, 0)],
    ],
)
def test_invalid_paths_are_rejected(path):
    with pytest.raises(ValueError):
        polyline_length(path)



def test_continuous_pose_witness_matches_scalar_first_exit_simulator():
    path = [
        [0.0, 0.0],
        [1.00000008, 0.0],
        [0.22582248, 1.35696530],
        [-1.98966377, 0.47819383],
    ]
    result = evaluate_polyline_worst_case(path, TRIANGLE, bisection_iterations=42)
    assert result.witness_start is not None
    assert result.witness_theta is not None
    scalar_distance = first_exit_distance(
        path,
        result.witness_start,
        result.witness_theta,
        TRIANGLE,
    )
    assert scalar_distance == pytest.approx(result.worst_case_distance, abs=2e-5)


def test_clockwise_triangle_vertex_order_is_supported():
    clockwise = TRIANGLE[[0, 2, 1]]
    diameter = triangle_diameter(clockwise)
    path = [(0.0, 0.0), (diameter + 0.05, 0.0)]
    result = evaluate_polyline_worst_case(path, clockwise, bisection_iterations=40)
    assert result.guaranteed
    assert result.worst_case_distance == pytest.approx(diameter, abs=2e-8)
