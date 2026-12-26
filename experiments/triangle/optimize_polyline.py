"""Optimize a polyline with a configurable number of straight segments."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.geometry import scalene_triangle, triangle_angles, triangle_side_lengths
from src.polyline_search import optimize_polyline_path
from src.polyline import polyline_prefix
from experiments.triangle.optimize_path import _world_prefix, write_witness_svg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optimize a piecewise-linear escape path with 3+ segments."
    )
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--bisection-iterations", type=int, default=30)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto selects CUDA when a CUDA-enabled PyTorch build is available.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Maximum candidates transferred to the GPU per batch.",
    )
    parser.add_argument("--apex-x", type=float, default=0.32)
    parser.add_argument("--apex-y", type=float, default=2.5)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.segments < 3:
        parser.error("--segments must be at least 3.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    if args.device == "auto":
        from src.gpu_evaluation import cuda_is_available
        device = "cuda" if cuda_is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda":
        from src.gpu_evaluation import cuda_is_available
        if not cuda_is_available():
            parser.error("CUDA requested, but PyTorch cannot access a CUDA GPU.")

    triangle = scalene_triangle(args.apex_x, args.apex_y)
    result = optimize_polyline_path(
        triangle,
        segment_count=args.segments,
        maxiter=args.maxiter,
        population_size=args.population,
        seed=args.seed,
        bisection_iterations=args.bisection_iterations,
        device=device,
        batch_size=args.batch_size,
    )

    output_dir = (
        Path(__file__).resolve().parent / "results"
        if args.output_dir is None
        else args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation = result.evaluation
    path_array = np.asarray(result.path, dtype=float)
    witness_points = None
    if (
        evaluation.guaranteed
        and evaluation.witness_theta is not None
        and evaluation.witness_start is not None
    ):
        witness_points = _world_prefix(
            path_array,
            evaluation.worst_case_distance,
            evaluation.witness_start,
            evaluation.witness_theta,
        )

    distance = (
        evaluation.worst_case_distance
        if math.isfinite(evaluation.worst_case_distance)
        else None
    )
    payload = {
        "method": "arbitrary-segment polyline; analytic continuous-pose containment; differential evolution",
        "segment_count": args.segments,
        "evaluation_device": device,
        "population_storage": "SciPy NumPy population in host RAM",
        "gpu_batch_size": args.batch_size if device == "cuda" else None,
        "evaluation_dtype": "float64",
        "triangle": triangle.tolist(),
        "side_lengths": triangle_side_lengths(triangle).tolist(),
        "interior_angles_degrees": np.rad2deg(triangle_angles(triangle)).tolist(),
        "parameters": list(result.parameters),
        "path_local": [list(point) for point in result.path],
        "guaranteed_for_continuous_pose_test": evaluation.guaranteed,
        "worst_case_distance": distance,
        "total_path_length": evaluation.total_length,
        "witness_theta_radians": evaluation.witness_theta,
        "witness_start": evaluation.witness_start,
        "optimizer_objective": result.objective,
        "optimizer_evaluations": result.evaluations,
        "optimizer_generations": result.generations,
        "optimizer_success": result.success,
        "optimizer_message": result.message,
        "limitations": [
            f"Optimization is restricted to {args.segments} straight segments.",
            "Differential evolution is a numerical heuristic, not a global optimality proof.",
            "Continuous pose feasibility uses floating-point support-function intervals and bisection.",
            "The winning candidate is independently re-evaluated by the scalar CPU evaluator.",
        ],
    }

    stem = f"{args.segments}_segment_search"
    json_path = output_dir / f"{stem}.json"
    svg_path = output_dir / f"{args.segments}_segment_witness.svg"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_witness_svg(
        triangle,
        witness_points,
        svg_path,
        strategy_label=f"{args.segments}-segment strategy",
    )

    print("Bellman arbitrary-polyline path search")
    print(f"Segments               : {args.segments}")
    print("Triangle side lengths : " + ", ".join(
        f"{value:.9f}" for value in triangle_side_lengths(triangle)
    ))
    print("Triangle angles       : " + ", ".join(
        f"{value:.6f}" for value in np.rad2deg(triangle_angles(triangle))
    ) + " degrees")
    print(f"Evaluation device      : {device}")
    if device == "cuda":
        print(f"GPU batch size         : {args.batch_size}")
    print(f"Guaranteed             : {evaluation.guaranteed}")
    if evaluation.guaranteed:
        print(f"Worst-case distance    : {evaluation.worst_case_distance:.12f}")
    else:
        print("Worst-case distance    : no guaranteed escape within candidate path")
    print(f"Total path length      : {evaluation.total_length:.12f}")
    print(f"Path vertices          : {result.path}")
    print(f"Optimizer evaluations  : {result.evaluations}")
    print(f"Optimizer generations  : {result.generations}")
    print(f"JSON                   : {json_path}")
    print(f"SVG                    : {svg_path}")
    print("NOTE: Numerical search only; no global optimality claim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
