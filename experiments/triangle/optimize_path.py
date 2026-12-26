"""Search a three-segment escape path for the sharp scalene triangle."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.geometry import (
    scalene_triangle,
    triangle_angles,
    triangle_side_lengths,
)
from src.path_search import optimize_three_segment_path
from src.polyline import polyline_prefix


def _world_prefix(
    path: np.ndarray,
    distance: float,
    start: tuple[float, float],
    theta: float,
) -> np.ndarray:
    prefix = polyline_prefix(path, distance)
    cosine, sine = math.cos(theta), math.sin(theta)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return np.asarray(start) + prefix @ rotation.T


def write_witness_svg(
    triangle: np.ndarray,
    world_path: np.ndarray | None,
    output_path: Path,
    *,
    strategy_label: str = "three-segment strategy",
) -> None:
    """Write the worst-case witness configuration as an SVG diagram."""
    width, height = 900, 700
    margin = 70
    all_points = triangle if world_path is None else np.vstack((triangle, world_path))
    minimum = np.min(all_points, axis=0)
    maximum = np.max(all_points, axis=0)
    span = np.maximum(maximum - minimum, 1e-6)
    padding = 0.08 * float(np.max(span))
    minimum -= padding
    maximum += padding
    span = maximum - minimum

    scale = min(
        (width - 2 * margin) / span[0],
        (height - 2 * margin) / span[1],
    )

    def xy(point: np.ndarray) -> tuple[float, float]:
        x = margin + (point[0] - minimum[0]) * scale
        y = height - margin - (point[1] - minimum[1]) * scale
        return float(x), float(y)

    triangle_points = [xy(point) for point in triangle]
    triangle_string = " ".join(f"{x:.2f},{y:.2f}" for x, y in triangle_points)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="450" y="32" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">Worst-case witness: {strategy_label}</text>',
        f'<polygon points="{triangle_string}" fill="#dbeafe" stroke="#1d4ed8" stroke-width="3"/>',
    ]

    for label, point in zip(("A", "B", "C"), triangle):
        x, y = xy(point)
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#1d4ed8"/>')
        parts.append(
            f'<text x="{x + 9:.2f}" y="{y - 9:.2f}" font-family="sans-serif" font-size="16">{label}</text>'
        )

    if world_path is not None and len(world_path) >= 2:
        path_points = [xy(point) for point in world_path]
        path_string = " ".join(f"{x:.2f},{y:.2f}" for x, y in path_points)
        parts.append(
            f'<polyline points="{path_string}" fill="none" stroke="#dc2626" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        x0, y0 = path_points[0]
        xe, ye = path_points[-1]
        parts.append(f'<circle cx="{x0:.2f}" cy="{y0:.2f}" r="6" fill="#16a34a"/>')
        parts.append(f'<circle cx="{xe:.2f}" cy="{ye:.2f}" r="6" fill="#dc2626"/>')
        parts.append(
            '<text x="450" y="675" text-anchor="middle" font-family="sans-serif" font-size="13" fill="#444">Green: initial position    Red: limiting first boundary contact</text>'
        )
    else:
        parts.append(
            '<text x="450" y="675" text-anchor="middle" font-family="sans-serif" font-size="13">No witness path available.</text>'
        )

    parts.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optimize a three-segment path using continuous translation and heading feasibility."
    )
    parser.add_argument("--apex-x", type=float, default=0.32)
    parser.add_argument("--apex-y", type=float, default=2.5)
    parser.add_argument("--maxiter", type=int, default=30)
    parser.add_argument("--population", type=int, default=35)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--bisection-iterations", type=int, default=30)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Evaluation device: auto selects CUDA when a CUDA-enabled PyTorch build is available.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Maximum candidates transferred to the GPU at once (default: 128).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.device == "auto":
        from src.gpu_evaluation import cuda_is_available
        device = "cuda" if cuda_is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda":
        from src.gpu_evaluation import cuda_is_available
        if not cuda_is_available():
            parser.error("CUDA requested, but PyTorch cannot access a CUDA GPU.")
    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer.")

    triangle = scalene_triangle(args.apex_x, args.apex_y)
    result = optimize_three_segment_path(
        triangle,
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
        else Path(args.output_dir)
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

    worst_case_distance = (
        evaluation.worst_case_distance
        if math.isfinite(evaluation.worst_case_distance)
        else None
    )
    payload = {
        "method": "three-segment polyline; analytic continuous-pose containment; differential evolution",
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
        "worst_case_distance": worst_case_distance,
        "total_path_length": evaluation.total_length,
        "witness_theta_radians": evaluation.witness_theta,
        "witness_start": evaluation.witness_start,
        "optimizer_objective": result.objective,
        "optimizer_evaluations": result.evaluations,
        "optimizer_generations": result.generations,
        "optimizer_success": result.success,
        "optimizer_message": result.message,
        "limitations": [
            "Optimization is restricted to three straight segments and two turns.",
            "Differential evolution is a numerical heuristic, not a global optimality proof.",
            "Continuous position and heading feasibility uses analytic support-function intervals, floating-point arithmetic, and bisection.",
        ],
    }

    json_path = output_dir / "three_segment_search.json"
    svg_path = output_dir / "three_segment_witness.svg"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_witness_svg(triangle, witness_points, svg_path)

    print("Bellman sharp-scalene three-segment path search")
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
    print("NOTE: Three-segment family only; no global optimality claim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
