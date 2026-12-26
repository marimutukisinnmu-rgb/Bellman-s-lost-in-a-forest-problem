"""Numerical search over three-segment (two-turn) escape paths."""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Sequence

import numpy as np

from .geometry import scalene_triangle, triangle_diameter
from .polyline import PolylineEvaluation, evaluate_polyline_worst_case


# Seed from an earlier sampled search, subsequently checked against the
# continuous-position / continuous-heading containment evaluator.
DEFAULT_SEED_PARAMETERS = np.array(
    [1.00000008, 1.56227583, 2.38340483, 2.08925823, -2.76397799],
    dtype=float,
)


@dataclass(frozen=True)
class ThreeSegmentSearchResult:
    parameters: tuple[float, float, float, float, float]
    path: tuple[tuple[float, float], ...]
    evaluation: PolylineEvaluation
    objective: float
    evaluations: int
    generations: int
    success: bool
    message: str


def three_segment_path(parameters: Sequence[float]) -> np.ndarray:
    """Build a 3-leg path from lengths and local headings.

    Parameters are (length_1, length_2, length_3, heading_2, heading_3).
    The first leg points along local +x. Headings 2 and 3 are absolute local
    directions in radians; the unknown global orientation is handled by the
    evaluator over the full heading circle.
    """
    values = np.asarray(parameters, dtype=float)
    if values.shape != (5,) or not np.all(np.isfinite(values)):
        raise ValueError("parameters must contain five finite numbers")
    lengths = values[:3]
    if np.any(lengths < 0.0):
        raise ValueError("segment lengths must be non-negative")

    headings = (0.0, float(values[3]), float(values[4]))
    points = [np.array([0.0, 0.0])]
    for length, heading in zip(lengths, headings):
        step = float(length) * np.array([math.cos(heading), math.sin(heading)])
        points.append(points[-1] + step)
    return np.asarray(points, dtype=float)


def _default_seed_for_triangle(triangle: np.ndarray) -> np.ndarray | None:
    canonical = scalene_triangle()
    if np.allclose(triangle, canonical, atol=1e-12, rtol=0.0):
        return DEFAULT_SEED_PARAMETERS.copy()
    return None


def optimize_three_segment_path(
    triangle: Sequence[Sequence[float]] | None = None,
    *,
    maxiter: int = 30,
    population_size: int = 35,
    seed: int = 20261226,
    bisection_iterations: int = 30,
    device: str = "cpu",
    batch_size: int = 128,
) -> ThreeSegmentSearchResult:
    """Search a 3-segment path using continuous-pose evaluation.

    Differential evolution searches five parameters. Candidate paths that can
    remain completely inside the triangle for some initial pose receive a
    large penalty. Feasible candidates are scored by their continuous-pose
    worst-case first-exit distance.

    The search is restricted to three segments and is a numerical heuristic,
    not a global optimality proof.
    """
    try:
        from scipy.optimize import differential_evolution
    except ImportError as exc:
        raise RuntimeError(
            "SciPy is required for path optimization; install requirements-dev.txt"
        ) from exc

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
    bounds = [(0.0, max_leg)] * 3 + [(-math.pi, math.pi)] * 2

    rng = np.random.default_rng(seed)
    dimension = 5
    lower = np.array([bound[0] for bound in bounds])
    upper = np.array([bound[1] for bound in bounds])
    population = rng.uniform(
        low=lower,
        high=upper,
        size=(population_size, dimension),
    )

    # A straight path longer than the triangle diameter is a guaranteed
    # baseline and keeps at least one feasible candidate in the population.
    population[0] = np.array([diameter + 1e-5 * diameter, 0.0, 0.0, 0.0, 0.0])

    known_seed = _default_seed_for_triangle(vertices)
    if known_seed is not None and population_size >= 2:
        population[1] = known_seed

        # Nearby deterministic perturbations help the population refine the
        # already checked candidate rather than relying on random discovery.
        length_scale = max(0.08 * diameter, 0.02)
        for index in range(2, min(population_size, 7)):
            candidate = known_seed + rng.normal(
                loc=0.0,
                scale=np.array([length_scale] * 3 + [0.18, 0.18]),
            )
            population[index] = np.clip(candidate, lower, upper)

    candidate_evaluations = 0

    def objective(parameters: np.ndarray) -> float:
        nonlocal candidate_evaluations
        candidate_evaluations += 1
        path = three_segment_path(parameters)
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
            raise ValueError("vectorized optimizer input must have shape (5, candidate_count)")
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
    best_path = three_segment_path(best_parameters)
    final_evaluation = evaluate_polyline_worst_case(
        best_path,
        vertices,
        bisection_iterations=max(45, bisection_iterations),
    )

    return ThreeSegmentSearchResult(
        parameters=tuple(float(value) for value in best_parameters),
        path=tuple(tuple(float(value) for value in point) for point in best_path),
        evaluation=final_evaluation,
        objective=float(result.fun),
        evaluations=int(candidate_evaluations),
        generations=int(result.nit),
        success=bool(result.success),
        message=str(result.message),
    )
