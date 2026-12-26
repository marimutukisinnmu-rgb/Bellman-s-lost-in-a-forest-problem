"""Tests for arbitrary-segment path parameterization."""
import numpy as np
import pytest

from src.geometry import scalene_triangle
from src.path_search import three_segment_path
from src.polyline import evaluate_polyline_worst_case
from src.polyline_search import (
    DEFAULT_BEST_THREE_SEGMENT_PARAMETERS,
    _seed_for_segment_count,
    polyline_from_parameters,
)
from src.gpu_evaluation import evaluate_parameter_batch


def test_four_segment_seed_preserves_the_best_three_segment_path_exactly():
    four_segment_parameters = _seed_for_segment_count(4)
    four_segment_path = polyline_from_parameters(four_segment_parameters)
    original_path = three_segment_path(DEFAULT_BEST_THREE_SEGMENT_PARAMETERS)

    assert four_segment_parameters.shape == (7,)
    assert four_segment_path.shape == (5, 2)
    np.testing.assert_allclose(
        four_segment_path[[0, 1, 2, 4]],
        original_path,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        four_segment_path[3],
        (original_path[2] + original_path[3]) / 2.0,
        rtol=0.0,
        atol=1e-12,
    )


def test_five_segment_seed_preserves_the_same_geometric_path():
    five_segment_path = polyline_from_parameters(_seed_for_segment_count(5))
    original_path = three_segment_path(DEFAULT_BEST_THREE_SEGMENT_PARAMETERS)

    assert five_segment_path.shape == (6, 2)
    np.testing.assert_allclose(five_segment_path[0], original_path[0], atol=1e-12)
    np.testing.assert_allclose(five_segment_path[1], original_path[1], atol=1e-12)
    np.testing.assert_allclose(five_segment_path[2], original_path[2], atol=1e-12)
    np.testing.assert_allclose(five_segment_path[-1], original_path[-1], atol=1e-12)


@pytest.mark.parametrize(
    "parameters",
    [
        [1.0, 2.0, 3.0, 0.0],
        [1.0, 2.0, -0.1, 0.0, 0.0],
        [1.0, 2.0, 3.0, float("nan"), 0.0],
        [1.0, 2.0],
    ],
)
def test_invalid_polyline_parameters_are_rejected(parameters):
    with pytest.raises(ValueError):
        polyline_from_parameters(parameters)


def test_four_segment_tensor_evaluator_matches_scalar_cpu_evaluator():
    pytest.importorskip("torch")

    triangle = scalene_triangle()
    parameters = _seed_for_segment_count(4)
    path = polyline_from_parameters(parameters)

    tensor_objective = evaluate_parameter_batch(
        np.asarray([parameters]),
        triangle,
        device="cpu",
        batch_size=1,
        bisection_iterations=24,
    )[0]
    scalar = evaluate_polyline_worst_case(
        path,
        triangle,
        bisection_iterations=24,
    )
    expected = (
        scalar.worst_case_distance
        if scalar.guaranteed
        else 100.0 * 2.590829982843336 + scalar.total_length
    )
    assert tensor_objective == pytest.approx(expected, abs=3e-6)


def test_four_segment_embedded_seed_has_same_scalar_value_as_three_segments():
    triangle = scalene_triangle()
    three_path = three_segment_path(DEFAULT_BEST_THREE_SEGMENT_PARAMETERS)
    four_path = polyline_from_parameters(_seed_for_segment_count(4))

    three_result = evaluate_polyline_worst_case(
        three_path, triangle, bisection_iterations=26
    )
    four_result = evaluate_polyline_worst_case(
        four_path, triangle, bisection_iterations=26
    )

    assert three_result.guaranteed
    assert four_result.guaranteed
    assert four_result.worst_case_distance == pytest.approx(
        three_result.worst_case_distance, abs=3e-7
    )


def test_four_segment_cuda_evaluator_matches_scalar_cpu_evaluator():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available in this PyTorch environment")

    triangle = scalene_triangle()
    parameters = _seed_for_segment_count(4)
    path = polyline_from_parameters(parameters)

    cuda_objective = evaluate_parameter_batch(
        np.asarray([parameters]),
        triangle,
        device="cuda",
        batch_size=1,
        bisection_iterations=24,
    )[0]
    scalar = evaluate_polyline_worst_case(
        path,
        triangle,
        bisection_iterations=24,
    )
    assert scalar.guaranteed
    assert cuda_objective == pytest.approx(
        scalar.worst_case_distance, abs=3e-6
    )
