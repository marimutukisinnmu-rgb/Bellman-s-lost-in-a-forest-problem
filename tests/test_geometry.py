"""Tests for equilateral helpers and the sharp scalene research triangle."""
import math

import numpy as np
import pytest

from src.geometry import (
    equilateral_triangle,
    point_in_triangle,
    scalene_triangle,
    triangle_angles,
    triangle_diameter,
    triangle_side_lengths,
)


def test_unit_equilateral_triangle_vertices():
    triangle = equilateral_triangle(side=1.0)
    expected = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]])
    np.testing.assert_allclose(triangle, expected, atol=1e-12)


def test_equilateral_triangle_area_is_sqrt_three_over_four():
    triangle = equilateral_triangle(side=1.0)
    a, b, c = triangle
    ab, ac = b - a, c - a
    area = abs(ab[0] * ac[1] - ab[1] * ac[0]) / 2.0
    assert area == pytest.approx(math.sqrt(3.0) / 4.0)


def test_equilateral_triangle_has_requested_side_length():
    assert triangle_side_lengths(equilateral_triangle(2.5)) == pytest.approx(
        [2.5, 2.5, 2.5]
    )


@pytest.mark.parametrize("side", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_equilateral_side_is_rejected(side):
    with pytest.raises(ValueError):
        equilateral_triangle(side=side)


def test_default_research_triangle_is_sharp_and_scalene():
    triangle = scalene_triangle()
    lengths = triangle_side_lengths(triangle)
    angles = np.rad2deg(triangle_angles(triangle))
    assert triangle[2] == pytest.approx([0.32, 2.5])
    assert lengths == pytest.approx([1.0, math.sqrt(6.7124), math.sqrt(6.3524)])
    assert len({round(float(length), 10) for length in lengths}) == 3
    assert angles[2] == pytest.approx(22.5105230206)
    assert angles[2] < 25.0


def test_custom_scalene_triangle_parameters_are_supported():
    triangle = scalene_triangle(apex_x=0.2, apex_y=0.9)
    assert triangle[2] == pytest.approx([0.2, 0.9])
    assert len({round(float(length), 10) for length in triangle_side_lengths(triangle)}) == 3


@pytest.mark.parametrize(
    "apex_x,apex_y",
    [(0.5, 0.8), (0.0, 1.0), (1.0, 1.0), (0.3, 0.0), (0.3, -1.0), (float("nan"), 1.0)],
)
def test_invalid_or_isosceles_scalene_parameters_are_rejected(apex_x, apex_y):
    with pytest.raises(ValueError):
        scalene_triangle(apex_x, apex_y)


def test_triangle_diameter_is_longest_side():
    assert triangle_diameter(scalene_triangle()) == pytest.approx(math.sqrt(6.7124))


def test_triangle_angles_sum_to_pi():
    assert sum(triangle_angles(scalene_triangle())) == pytest.approx(math.pi)


def test_point_inside_triangle_is_detected():
    assert point_in_triangle([0.5, 0.5], scalene_triangle())


def test_boundary_inclusion_is_configurable():
    triangle = scalene_triangle()
    assert point_in_triangle([0.5, 0.0], triangle, include_boundary=True)
    assert not point_in_triangle([0.5, 0.0], triangle, include_boundary=False)


def test_point_outside_triangle_is_rejected():
    assert not point_in_triangle([2.0, 2.0], scalene_triangle())


def test_degenerate_triangle_is_rejected():
    with pytest.raises(ValueError):
        triangle_side_lengths([[0, 0], [1, 0], [2, 0]])
