"""Tests for the optional batched PyTorch evaluator."""
import numpy as np
import pytest

from src.geometry import scalene_triangle, triangle_diameter
from src.path_search import DEFAULT_SEED_PARAMETERS
from src.gpu_evaluation import evaluate_parameter_batch


def test_batched_torch_cpu_evaluator_handles_mixed_candidate_batches():
    pytest.importorskip("torch")

    triangle = scalene_triangle()
    diameter = triangle_diameter(triangle)
    parameters = np.asarray(
        [
            DEFAULT_SEED_PARAMETERS,
            [diameter * 1.00001, 0.0, 0.0, 0.0, 0.0],
            [0.2, 0.3, 0.4, 0.0, 0.0],
        ],
        dtype=float,
    )

    actual = evaluate_parameter_batch(
        parameters,
        triangle,
        device="cpu",
        batch_size=2,
        bisection_iterations=24,
    )

    assert actual.shape == (3,)
    assert actual[0] == pytest.approx(2.000886, abs=2e-4)
    assert actual[1] == pytest.approx(diameter, abs=2e-7)
    assert actual[2] == pytest.approx(100.0 * diameter + 0.9, abs=1e-8)


def test_batched_torch_cpu_results_do_not_depend_on_batch_size():
    pytest.importorskip("torch")

    triangle = scalene_triangle()
    parameters = np.asarray(
        [
            DEFAULT_SEED_PARAMETERS,
            [2.7, 0.0, 0.0, 0.0, 0.0],
            [0.9, 1.4, 2.2, 1.7, -2.4],
        ],
        dtype=float,
    )
    one_at_a_time = evaluate_parameter_batch(
        parameters, triangle, device="cpu", batch_size=1, bisection_iterations=18
    )
    together = evaluate_parameter_batch(
        parameters, triangle, device="cpu", batch_size=3, bisection_iterations=18
    )

    np.testing.assert_allclose(one_at_a_time, together, rtol=0.0, atol=1e-12)
