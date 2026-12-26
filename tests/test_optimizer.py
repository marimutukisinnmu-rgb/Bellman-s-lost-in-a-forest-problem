"""Tests for worst-case aggregation over a finite test set.

A candidate path that fails to escape for even one sampled initial pose has
an infinite worst-case distance. Passing these tests is not a continuous proof.
"""
import math

import pytest

from src.optimizer import worst_case_distance


def test_worst_case_is_maximum_finite_distance():
    assert worst_case_distance([0.2, 0.7, 0.4]) == pytest.approx(0.7)


def test_any_non_exiting_sample_makes_worst_case_infinite():
    assert math.isinf(worst_case_distance([0.2, None, 0.4]))


def test_all_non_exiting_samples_return_infinity():
    assert math.isinf(worst_case_distance([None, None]))


def test_empty_sample_set_is_rejected():
    with pytest.raises(ValueError):
        worst_case_distance([])
