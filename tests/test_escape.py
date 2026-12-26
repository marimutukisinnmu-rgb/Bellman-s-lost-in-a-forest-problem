"""First-exit distance tests on the sharp scalene triangle."""
import math

import numpy as np
import pytest

from src.geometry import scalene_triangle
from src.escape import first_exit_distance


TRIANGLE = scalene_triangle()


def test_starting_on_boundary_means_zero_escape_distance():
    path = [(0.0, 0.0), (1.0, 0.0)]
    assert first_exit_distance(path, (0.5, 0.0), 0.0, TRIANGLE) == pytest.approx(0.0)


def test_straight_path_exits_through_base_at_known_distance():
    path = [(0.0, 0.0), (1.0, 0.0)]
    distance = first_exit_distance(path, (0.5, 0.2), -math.pi / 2.0, TRIANGLE)
    assert distance == pytest.approx(0.2)


def test_path_that_stays_inside_has_no_exit_within_its_length():
    path = [(0.0, 0.0), (0.01, 0.0)]
    assert first_exit_distance(path, (0.5, 0.5), 0.0, TRIANGLE) is None


def test_invalid_start_outside_triangle_is_rejected():
    path = [(0.0, 0.0), (1.0, 0.0)]
    with pytest.raises(ValueError):
        first_exit_distance(path, (2.0, 2.0), 0.0, TRIANGLE)


def test_path_can_exit_at_a_vertex():
    centroid = TRIANGLE.mean(axis=0)
    target = TRIANGLE[2]
    direction = target - centroid
    theta = math.atan2(float(direction[1]), float(direction[0]))
    expected_distance = float(np.linalg.norm(direction))
    path = [(0.0, 0.0), (3.0, 0.0)]
    distance = first_exit_distance(path, centroid, theta, TRIANGLE)
    assert distance == pytest.approx(expected_distance)
