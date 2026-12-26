"""Segment intersection contract.

segment_intersection(a, b, c, d) returns the smallest parameter t in [0, 1]
for which a + t * (b - a) lies on segment cd, or None if disjoint.
Collinear overlap and endpoint contact count as intersections.
"""
import pytest

from src.intersection import segment_intersection


def test_proper_crossing_returns_parameter_on_first_segment():
    assert segment_intersection((0, 0), (2, 0), (1, -1), (1, 1)) == pytest.approx(0.5)


def test_endpoint_contact_counts_as_intersection():
    assert segment_intersection((0, 0), (1, 0), (1, 0), (1, 1)) == pytest.approx(1.0)


def test_parallel_disjoint_segments_do_not_intersect():
    assert segment_intersection((0, 0), (1, 0), (0, 1), (1, 1)) is None


def test_collinear_disjoint_segments_do_not_intersect():
    assert segment_intersection((0, 0), (1, 0), (2, 0), (3, 0)) is None


def test_collinear_overlap_returns_first_overlap_parameter():
    assert segment_intersection((0, 0), (3, 0), (1, 0), (2, 0)) == pytest.approx(1 / 3)


def test_reversed_collinear_overlap_returns_first_encountered_parameter():
    assert segment_intersection((3, 0), (0, 0), (1, 0), (2, 0)) == pytest.approx(1 / 3)


def test_degenerate_first_segment_on_second_segment():
    assert segment_intersection((1, 0), (1, 0), (0, 0), (2, 0)) == pytest.approx(0.0)


def test_degenerate_first_segment_off_second_segment():
    assert segment_intersection((1, 1), (1, 1), (0, 0), (2, 0)) is None
