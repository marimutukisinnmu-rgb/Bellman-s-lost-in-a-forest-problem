"""Full-heading resolution-convergence study for a sharp scalene triangle.

The same full-circle theta grid is used for each nested barycentric position
grid. This reveals whether a coarse spatial grid underestimates the sampled
straight-ray worst distance. It remains a finite numerical experiment.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from src.geometry import scalene_triangle
from .theta_scan import _straight_ray_exit_distances, sample_interior_grid


def scan_convergence(
    resolutions: tuple[int, ...] = (20, 40, 80, 160),
    angle_min_deg: float = 0.0,
    angle_max_deg: float = 359.0,
    angle_step_deg: float = 1.0,
    triangle: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Measure the maximum sampled straight-ray distance at each grid size."""
    if not resolutions:
        raise ValueError("resolutions must not be empty")
    normalized_resolutions = tuple(resolutions)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 3
        for value in normalized_resolutions
    ):
        raise ValueError("every resolution must be an integer >= 3")
    if tuple(sorted(set(normalized_resolutions))) != normalized_resolutions:
        raise ValueError("resolutions must be strictly increasing and unique")

    values = (angle_min_deg, angle_max_deg, angle_step_deg)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("angle range and step must be finite")
    if angle_step_deg <= 0.0 or angle_max_deg < angle_min_deg:
        raise ValueError("invalid angle range or step")

    interval_count = (angle_max_deg - angle_min_deg) / angle_step_deg
    rounded_count = round(interval_count)
    if not math.isclose(interval_count, rounded_count, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("angle range must be divisible by angle_step_deg")

    angles_deg = angle_min_deg + np.arange(rounded_count + 1) * angle_step_deg
    angles = np.deg2rad(angles_deg)
    vertices = scalene_triangle() if triangle is None else np.asarray(triangle, dtype=float)
    if vertices.shape != (3, 2) or not np.all(np.isfinite(vertices)):
        raise ValueError("triangle must contain exactly three finite 2D vertices")
    results: list[dict[str, float]] = []

    for resolution in normalized_resolutions:
        starts = sample_interior_grid(resolution, vertices)
        distances = _straight_ray_exit_distances(starts, angles, vertices)

        flat_index = int(np.argmax(distances))
        start_index, angle_index = np.unravel_index(flat_index, distances.shape)
        worst_distance = float(distances[start_index, angle_index])
        worst_start = starts[start_index]

        results.append(
            {
                "resolution": float(resolution),
                "sample_count": float(len(starts)),
                "theta_steps": float(len(angles)),
                "worst_distance": worst_distance,
                "worst_theta_deg": float(angles_deg[angle_index]),
                "worst_start_x": float(worst_start[0]),
                "worst_start_y": float(worst_start[1]),
            }
        )

    return results


def write_csv(records: list[dict[str, float]], output_path: Path) -> None:
    """Write the convergence table as UTF-8 CSV."""
    if not records:
        raise ValueError("records must not be empty")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "resolution",
        "sample_count",
        "theta_steps",
        "worst_distance",
        "worst_theta_deg",
        "worst_start_x",
        "worst_start_y",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def write_svg(records: list[dict[str, float]], output_path: Path) -> None:
    """Plot the sampled maximum against position-grid resolution."""
    if not records:
        raise ValueError("records must not be empty")

    width, height = 900, 540
    left, right, top, bottom = 95, 35, 55, 85
    plot_width = width - left - right
    plot_height = height - top - bottom

    resolutions = [row["resolution"] for row in records]
    distances = [row["worst_distance"] for row in records]
    x_min, x_max = min(resolutions), max(resolutions)
    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0
    y_min = min(0.0, min(distances) - 0.02)
    y_max = max(1.02, max(distances) + 0.02)

    def x_pos(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def y_pos(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="30" text-anchor="middle" font-family="sans-serif" font-size="21" font-weight="bold">Sharp scalene triangle: full-heading position-grid convergence</text>',
    ]

    for tick in range(6):
        value = y_min + (y_max - y_min) * tick / 5.0
        y = y_pos(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#dddddd"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" font-family="sans-serif" font-size="13">{value:.3f}</text>'
        )

    parts.append(
        f'<line x1="{left}" y1="{y_pos(1.0):.2f}" x2="{left + plot_width}" y2="{y_pos(1.0):.2f}" stroke="#b35c00" stroke-width="1.5" stroke-dasharray="7 5"/>'
    )
    parts.append(
        f'<text x="{left + plot_width - 4}" y="{y_pos(1.0) - 8:.2f}" text-anchor="end" font-family="sans-serif" font-size="12" fill="#8a4700">side length = 1</text>'
    )

    coordinates = " ".join(
        f'{x_pos(row["resolution"]):.2f},{y_pos(row["worst_distance"]):.2f}'
        for row in records
    )
    parts.append(
        f'<polyline points="{coordinates}" fill="none" stroke="#1769aa" stroke-width="2.5"/>'
    )

    for row in records:
        x = x_pos(row["resolution"])
        y = y_pos(row["worst_distance"])
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#1769aa"/>')
        parts.append(
            f'<text x="{x:.2f}" y="{y - 12:.2f}" text-anchor="middle" font-family="sans-serif" font-size="12">{row["worst_distance"]:.6f}</text>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{top + plot_height + 24}" text-anchor="middle" font-family="sans-serif" font-size="13">{int(row["resolution"])}</text>'
        )

    parts.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#222222"/>',
            f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#222222"/>',
            f'<text x="{left + plot_width / 2}" y="{height - 22}" text-anchor="middle" font-family="sans-serif" font-size="16">Barycentric grid resolution</text>',
            f'<text x="24" y="{top + plot_height / 2}" transform="rotate(-90 24 {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="16">Maximum sampled exit distance</text>',
            '<text x="450" y="520" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#555555">Finite position and angle grids only; not a continuous worst-case proof.</text>',
            "</svg>",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def run_experiment(
    resolutions: tuple[int, ...] = (20, 40, 80, 160),
    angle_min_deg: float = 0.0,
    angle_max_deg: float = 359.0,
    angle_step_deg: float = 1.0,
    output_dir: Path | None = None,
    triangle: np.ndarray | None = None,
) -> tuple[list[dict[str, float]], Path, Path]:
    """Run convergence study and write CSV and SVG."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "results"
    else:
        output_dir = Path(output_dir)

    records = scan_convergence(
        resolutions=resolutions,
        angle_min_deg=angle_min_deg,
        angle_max_deg=angle_max_deg,
        angle_step_deg=angle_step_deg,
        triangle=triangle,
    )
    csv_path = output_dir / "theta_convergence.csv"
    svg_path = output_dir / "theta_convergence.svg"
    write_csv(records, csv_path)
    write_svg(records, svg_path)
    return records, csv_path, svg_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Study convergence of the sampled straight-ray worst distance."
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=[20, 40, 80, 160],
        help="Increasing barycentric grid resolutions",
    )
    parser.add_argument("--angle-min", type=float, default=0.0)
    parser.add_argument("--angle-max", type=float, default=359.0)
    parser.add_argument("--angle-step", type=float, default=1.0)
    parser.add_argument("--apex-x", type=float, default=0.32)
    parser.add_argument("--apex-y", type=float, default=2.5)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    records, csv_path, svg_path = run_experiment(
        resolutions=tuple(args.resolutions),
        angle_min_deg=args.angle_min,
        angle_max_deg=args.angle_max,
        angle_step_deg=args.angle_step,
        output_dir=args.output_dir,
        triangle=scalene_triangle(args.apex_x, args.apex_y),
    )

    print("Bellman scalene-triangle full-angle position-grid convergence")
    print(f"Theta range : {args.angle_min:g} to {args.angle_max:g} degrees")
    print(f"Theta step  : {args.angle_step:g} degrees")
    print()
    for row in records:
        print(
            f"resolution={int(row['resolution']):4d} "
            f"positions={int(row['sample_count']):6d} "
            f"max={row['worst_distance']:.12f} "
            f"theta={row['worst_theta_deg']:.4f} degrees "
            f"start=({row['worst_start_x']:.9f}, {row['worst_start_y']:.9f})"
        )
    print()
    print(f"CSV: {csv_path}")
    print(f"SVG: {svg_path}")
    print("NOTE: These are finite-grid observations, not a continuous minimax proof.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
