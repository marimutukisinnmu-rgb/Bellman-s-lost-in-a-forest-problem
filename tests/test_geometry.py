"""Tests for the normalized equilateral-triangle geometry.

Expected API:
    equilateral_triangle(side=1.0) -> numpy.ndarray with vertices A, B, C.
    point_in_triangle(point, triangle, *, include_boundary=True) -> bool
"""
import math

import numpy as np
import pytest

from src.geometry import equilateral_triangle, point_in_triangle


def test_unit_equilateral_triangle_vertices():
    triangle = equilateral_triangle(side=1.0)
    expected = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]]
    )
    np.testing.assert_allclose(triangle, expected, atol=1e-12)


def test_equilateral_triangle_area_is_sqrt_three_over_four():
    triangle = equilateral_triangle(side=1.0)
    a, b, c = triangle
    ab = b - a
    ac = c - a
    cross_2d = ab[0] * ac[1] - ab[1] * ac[0]
    area = abs(cross_2d) / 2.0
    assert area == pytest.approx(math.sqrt(3.0) / 4.0)


def test_equilateral_triangle_has_requested_side_length():
    triangle = equilateral_triangle(side=2.5)
    lengths = [
        np.linalg.norm(triangle[(i + 1) % 3] - triangle[i])
        for i in range(3)
    ]
    assert lengths == pytest.approx([2.5, 2.5, 2.5])


@pytest.mark.parametrize("side", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_side_is_rejected(side):
    with pytest.raises(ValueError):
        equilateral_triangle(side=side)


def test_point_inside_triangle_is_detected():
    triangle = equilateral_triangle()
    assert point_in_triangle([0.5, 0.2], triangle)


def test_boundary_inclusion_is_configurable():
    triangle = equilateral_triangle()
    assert point_in_triangle([0.5, 0.0], triangle, include_boundary=True)
    assert not point_in_triangle([0.5, 0.0], triangle, include_boundary=False)


def test_point_outside_triangle_is_rejected():
    triangle = equilateral_triangle()
    assert not point_in_triangle([2.0, 2.0], triangle)
