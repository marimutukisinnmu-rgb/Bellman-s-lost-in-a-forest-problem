"""Differential-evolution search over arbitrary piecewise-linear paths."""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

import numpy as np

from .geometry import scalene_triangle, triangle_diameter
from .polyline import PolylineEvaluation, evaluate_polyline_worst_case


# Best currently recorded three-segment candidate for the default triangle.
# Longer strategies are initialized with this exact geometric path, splitting
# its final leg into equal collinear pieces.
DEFAULT_BEST_THREE_SEGMENT_PARAMETERS = np.array(
    [
        1.0000021010177438,
        2.145076005129615,
        2.391797549230992,
        2.0909979507791263,
        1.4685643819077256,
    ],
    dtype=float,
)


@dataclass(frozen=True)
class PolylineSearchResult:
    """Search result for a path with an arbitrary number of segments."""

    parameters: tuple[float, ...]
    path: tuple[tuple[float, float], ...]
    evaluation: PolylineEvaluation
    objective: float
    evaluations: int
    generations: int
    success: bool
    message: str
    segment_count: int


def polyline_from_parameters(parameters: Sequence[float]) -> np.ndarray:
    """Build a local-coordinate polyline from lengths and absolute headings.

    The parameter vector contains n non-negative lengths followed by n-1
    headings. The first segment points along +x; global orientation is handled
    by the continuous-heading evaluator.
    """
    values = np.asarray(parameters, dtype=float)
    if values.ndim != 1 or values.size < 5 or values.size % 2 != 1:
        raise ValueError(
            "parameters must contain n segment lengths and n-1 headings (n >= 3)"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("parameters must contain only finite numbers")

    segment_count = (values.size + 1) // 2
    lengths = values[:segment_count]
    if np.any(lengths < 0.0):
        raise ValueError("segment lengths must be non-negative")

    headings = np.concatenate(([0.0], values[segment_count:]))
    steps = np.column_stack(
        (lengths * np.cos(headings), lengths * np.sin(headings))
    )
    points = np.vstack((np.zeros((1, 2), dtype=float), np.cumsum(steps, axis=0)))
    return points


def _seed_for_segment_count(segment_count: int) -> np.ndarray:
    """Embed the best three-segment candidate without changing its path."""
    first, second, third, heading_two, heading_three = (
        DEFAULT_BEST_THREE_SEGMENT_PARAMETERS
    )
    split_count = segment_count - 2
    lengths = np.concatenate(
        ([first, second], np.full(split_count, third / split_count))
    )
    headings = np.concatenate(([heading_two], np.full(split_count, heading_three)))
    return np.concatenate((lengths, headings))


def optimize_polyline_path(
    triangle: Sequence[Sequence[float]] | None = None,
    *,
    segment_count: int = 4,
    maxiter: int = 100,
    population_size: int = 40,
    seed: int = 20261227,
    bisection_iterations: int = 30,
    device: str = "cuda",
    batch_size: int = 8,
) -> PolylineSearchResult:
    """Optimize a polyline with three or more straight segments.

    Differential evolution explores 2*n-1 parameters. The population is
    stored in NumPy host memory; CUDA evaluation is performed in bounded
    batches. The winning candidate is always re-evaluated by the scalar CPU
    evaluator at higher bisection precision.
    """
    try:
        from scipy.optimize import differential_evolution
    except ImportError as exc:
        raise RuntimeError(
            "SciPy is required for optimization; install requirements-dev.txt"
        ) from exc

    if isinstance(segment_count, bool) or not isinstance(segment_count, int) or segment_count < 3:
        raise ValueError("segment_count must be an integer >= 3")
    if isinstance(maxiter, bool) or not isinstance(maxiter, int) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    if isinstance(population_size, bool) or not isinstance(population_size, int) or population_size < 5:
        raise ValueError("population_size must be an integer >= 5")
    if isinstance(bisection_iterations, bool) or not isinstance(bisection_iterations, int) or bisection_iterations < 10:
        raise ValueError("bisection_iterations must be an integer >= 10")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or 'cuda'")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    if device == "cuda":
        from .gpu_evaluation import evaluate_parameter_batch

    vertices = scalene_triangle() if triangle is None else np.asarray(triangle, dtype=float)
    diameter = triangle_diameter(vertices)
    max_leg = 1.5 * diameter
    dimension = 2 * segment_count - 1
    bounds = [(0.0, max_leg)] * segment_count + [(-math.pi, math.pi)] * (segment_count - 1)

    lower = np.asarray([item[0] for item in bounds], dtype=float)
    upper = np.asarray([item[1] for item in bounds], dtype=float)
    rng = np.random.default_rng(seed)
    population = rng.uniform(
        low=lower,
        high=upper,
        size=(population_size, dimension),
    )

    # The straight-line diameter bound is retained as a guaranteed baseline.
    population[0] = np.zeros(dimension, dtype=float)
    population[0, 0] = diameter + 1e-5 * diameter

    canonical = scalene_triangle()
    if np.allclose(vertices, canonical, atol=1e-12, rtol=0.0):
        incumbent = _seed_for_segment_count(segment_count)
        population[1] = incumbent
        length_scale = max(0.04 * diameter, 0.01)
        perturbation_scale = np.concatenate(
            (
                np.full(segment_count, length_scale),
                np.full(segment_count - 1, 0.10),
            )
        )
        for index in range(2, min(population_size, 10)):
            population[index] = np.clip(
                incumbent + rng.normal(0.0, perturbation_scale),
                lower,
                upper,
            )

    candidate_evaluations = 0

    def objective(parameters: np.ndarray) -> float:
        nonlocal candidate_evaluations
        candidate_evaluations += 1
        path = polyline_from_parameters(parameters)
        evaluation = evaluate_polyline_worst_case(
            path,
            vertices,
            bisection_iterations=bisection_iterations,
        )
        if not evaluation.guaranteed:
            return 100.0 * diameter + evaluation.total_length
        return evaluation.worst_case_distance

    def objective_vectorized(parameter_matrix: np.ndarray) -> np.ndarray:
        nonlocal candidate_evaluations
        matrix = np.asarray(parameter_matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != dimension:
            raise ValueError(
                f"vectorized optimizer input must have shape ({dimension}, candidate_count)"
            )
        candidates = np.ascontiguousarray(matrix.T)
        candidate_evaluations += len(candidates)
        return evaluate_parameter_batch(
            candidates,
            vertices,
            device="cuda",
            batch_size=batch_size,
            bisection_iterations=bisection_iterations,
        )

    use_vectorized = device == "cuda"
    result = differential_evolution(
        objective_vectorized if use_vectorized else objective,
        bounds=bounds,
        strategy="best1bin",
        maxiter=maxiter,
        popsize=population_size,
        tol=1e-5,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=False,
        init=population,
        seed=seed,
        updating="deferred" if use_vectorized else "immediate",
        workers=1,
        vectorized=use_vectorized,
    )

    best_parameters = np.asarray(result.x, dtype=float)
    best_path = polyline_from_parameters(best_parameters)
    final_evaluation = evaluate_polyline_worst_case(
        best_path,
        vertices,
        bisection_iterations=max(45, bisection_iterations),
    )

    return PolylineSearchResult(
        parameters=tuple(float(value) for value in best_parameters),
        path=tuple(tuple(float(value) for value in point) for point in best_path),
        evaluation=final_evaluation,
        objective=float(result.fun),
        evaluations=int(candidate_evaluations),
        generations=int(result.nit),
        success=bool(result.success),
        message=str(result.message),
        segment_count=segment_count,
    )
