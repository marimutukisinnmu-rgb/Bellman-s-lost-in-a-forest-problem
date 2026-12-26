"""Tests for three-segment path construction and continuous-pose candidate."""
import numpy as np
import pytest

from src.geometry import scalene_triangle, triangle_diameter
from src.path_search import DEFAULT_SEED_PARAMETERS, three_segment_path
from src.polyline import evaluate_polyline_worst_case


def test_three_segment_path_starts_at_local_origin_and_has_four_vertices():
    path = three_segment_path([1.0, 0.5, 0.25, 0.3, -0.8])
    assert path.shape == (4, 2)
    np.testing.assert_allclose(path[0], [0.0, 0.0], atol=1e-12)


def test_zero_turns_build_a_straight_path():
    path = three_segment_path([0.2, 0.3, 0.4, 0.0, 0.0])
    np.testing.assert_allclose(path[:, 1], 0.0, atol=1e-12)
    assert path[-1, 0] == pytest.approx(0.9)


def test_default_seed_is_a_valid_escape_candidate_for_sharp_scalene_triangle():
    triangle = scalene_triangle()
    path = three_segment_path(DEFAULT_SEED_PARAMETERS)
    result = evaluate_polyline_worst_case(path, triangle, bisection_iterations=42)
    assert result.guaranteed
    assert result.worst_case_distance < triangle_diameter(triangle)
    assert result.worst_case_distance == pytest.approx(2.000886, abs=2e-4)


@pytest.mark.parametrize(
    "parameters",
    [
        [1.0, 2.0, -1.0, 0.0, 0.0],
        [1.0, 2.0, 3.0, float("nan"), 0.0],
        [1.0, 2.0, 3.0, 0.0],
    ],
)
def test_invalid_three_segment_parameters_are_rejected(parameters):
    with pytest.raises(ValueError):
        three_segment_path(parameters)
