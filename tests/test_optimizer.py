"""Tests for worst-case aggregation over a finite test set.

This is a sampled diagnostic, not a proof of the continuous minimax optimum.
"""
import math

import pytest

from src.optimizer import worst_case_distance


def test_worst_case_is_maximum_finite_distance():
    assert worst_case_distance([0.2, 0.7, 0.4]) == pytest.approx(0.7)


def test_worst_case_ignores_none_for_non_exiting_samples():
    assert worst_case_distance([0.2, None, 0.4]) == pytest.approx(0.4)


def test_no_successful_escape_returns_infinity():
    assert math.isinf(worst_case_distance([None, None]))


def test_empty_sample_set_is_rejected():
    with pytest.raises(ValueError):
        worst_case_distance([])
