"""Rotation and heading-angle tests."""
import math

import numpy as np
import pytest

from src.theta import rotate_point, normalize_angle


def test_zero_angle_leaves_point_unchanged():
    point = (2.0, -3.0)
    np.testing.assert_allclose(rotate_point(point, 0.0), point, atol=1e-12)


def test_full_turn_is_equivalent_to_zero():
    point = (0.25, 0.75)
    np.testing.assert_allclose(
        rotate_point(point, 2.0 * math.pi),
        rotate_point(point, 0.0),
        atol=1e-12,
    )


def test_quarter_turn_rotates_counterclockwise():
    np.testing.assert_allclose(
        rotate_point((1.0, 0.0), math.pi / 2.0),
        (0.0, 1.0),
        atol=1e-12,
    )


def test_normalize_angle_is_in_half_open_turn():
    assert 0.0 <= normalize_angle(7.0 * math.pi) < 2.0 * math.pi
    assert normalize_angle(2.0 * math.pi) == pytest.approx(0.0)
    assert normalize_angle(-math.pi / 2.0) == pytest.approx(3.0 * math.pi / 2.0)
