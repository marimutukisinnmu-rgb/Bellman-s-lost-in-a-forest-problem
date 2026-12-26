"""Sweep the unknown initial heading theta for a straight-ahead strategy.

The experiment samples strictly interior starting points on a barycentric
lattice, rotates a fixed local path through a set of headings, and records the
largest observed first-exit distance for each heading.

This is a finite numerical diagnostic, not a proof of a continuous worst-case
bound or of optimality.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from src.escape import first_exit_distance
from src.geometry import equilateral_triangle


def sample_interior_grid(
    resolution: int,
    triangle: np.ndarray | None = None,
) -> np.ndarray:
    """Return a deterministic barycentric grid of strictly interior points.

    resolution controls the subdivision count along each edge. Points are
    generated as A + (i/resolution)(B-A) + (j/resolution)(C-A), where
    i >= 1, j >= 1, and i+j < resolution.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 3:
        raise ValueError("resolution must be an integer >= 3")

    vertices = equilateral_triangle() if triangle is None else np.asarray(triangle, dtype=float)
    if vertices.shape != (3, 2) or not np.all(np.isfinite(vertices)):
        raise ValueError("triangle must contain exactly three finite 2D vertices")

    a, b, c = vertices
    area_twice = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(float(area_twice)) <= 1e-14:
        raise ValueError("triangle must have non-zero area")

    points = []
    for i in range(1, resolution):
        for j in range(1, resolution - i):
            u = i / resolution
            v = j / resolution
            points.append(a + u * (b - a) + v * (c - a))

    return np.asarray(points, dtype=float)


def scan_theta(
    resolution: int = 40,
    theta_steps: int = 360,
    triangle: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Compute the sampled worst first-exit distance at each heading.

    The tested strategy is simply to continue along the initial heading. The
    local path is made twice as long as the triangle's first edge, which is
    longer than the diameter of an equilateral triangle and therefore reaches
    the boundary for every interior start and heading.
    """
    if isinstance(theta_steps, bool) or not isinstance(theta_steps, int) or theta_steps < 1:
        raise ValueError("theta_steps must be a positive integer")

    vertices = equilateral_triangle() if triangle is None else np.asarray(triangle, dtype=float)
    if vertices.shape != (3, 2) or not np.all(np.isfinite(vertices)):
        raise ValueError("triangle must contain exactly three finite 2D vertices")

    starts = sample_interior_grid(resolution, vertices)
    side_length = float(np.linalg.norm(vertices[1] - vertices[0]))
    if side_length <= 0.0:
        raise ValueError("triangle must have positive side lengths")

    path = [(0.0, 0.0), (2.0 * side_length, 0.0)]
    angles = np.linspace(0.0, 2.0 * math.pi, theta_steps, endpoint=False)

    records: list[dict[str, float]] = []
    for theta in angles:
        worst_distance = -math.inf
        worst_x = math.nan
        worst_y = math.nan

        for start in starts:
            distance = first_exit_distance(path, start, float(theta), vertices)
            if distance is None:
                worst_distance = math.inf
                worst_x = float(start[0])
                worst_y = float(start[1])
                break

            if distance > worst_distance:
                worst_distance = distance
                worst_x = float(start[0])
                worst_y = float(start[1])

        records.append(
            {
                "theta_rad": float(theta),
                "theta_deg": math.degrees(float(theta)),
                "worst_distance": float(worst_distance),
                "worst_start_x": worst_x,
                "worst_start_y": worst_y,
                "sample_count": float(len(starts)),
            }
        )

    return records


def write_csv(records: list[dict[str, float]], output_path: Path) -> None:
    """Write scan records as UTF-8 CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "theta_rad",
        "theta_deg",
        "worst_distance",
        "worst_start_x",
        "worst_start_y",
        "sample_count",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def write_svg(records: list[dict[str, float]], output_path: Path) -> None:
    """Create a theta-vs-worst-distance plot without extra packages."""
    if not records:
        raise ValueError("records must not be empty")

    width, height = 960, 560
    left, right, top, bottom = 100, 35, 55, 85
    plot_width = width - left - right
    plot_height = height - top - bottom

    finite_distances = [
        row["worst_distance"]
        for row in records
        if math.isfinite(row["worst_distance"])
    ]
    y_max = max(finite_distances, default=1.0) * 1.08
    y_max = max(y_max, 1e-9)

    def x_position(degrees: float) -> float:
        return left + (degrees / 360.0) * plot_width

    def y_position(distance: float) -> float:
        return top + plot_height - (distance / y_max) * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="480" y="30" text-anchor="middle" font-family="sans-serif" font-size="21" font-weight="bold">Straight-ahead strategy: sampled worst exit distance vs theta</text>',
    ]

    for tick in range(5):
        value = y_max * tick / 4.0
        y = y_position(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#dddddd"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" font-family="sans-serif" font-size="13">{value:.4f}</text>'
        )

    for degree in (0, 90, 180, 270, 360):
        x = x_position(float(degree))
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" stroke="#eeeeee"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{top + plot_height + 25}" text-anchor="middle" font-family="sans-serif" font-size="13">{degree}°</text>'
        )

    coordinates = []
    for row in records:
        distance = row["worst_distance"]
        if math.isfinite(distance):
            coordinates.append(
                f'{x_position(row["theta_deg"]):.2f},{y_position(distance):.2f}'
            )
    if records and all(math.isfinite(row["worst_distance"]) for row in records):
        first = records[0]
        coordinates.append(
            f'{x_position(360.0):.2f},{y_position(first["worst_distance"]):.2f}'
        )

    if coordinates:
        joined_coordinates = " ".join(coordinates)
        parts.append(
            f'<polyline points="{joined_coordinates}" fill="none" stroke="#1769aa" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    parts.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#222222" stroke-width="1.5"/>',
            f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#222222" stroke-width="1.5"/>',
            f'<text x="{left + plot_width / 2}" y="{height - 22}" text-anchor="middle" font-family="sans-serif" font-size="16">Initial heading theta (degrees)</text>',
            f'<text x="25" y="{top + plot_height / 2}" transform="rotate(-90 25 {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="16">Worst sampled exit distance</text>',
            '<text x="480" y="535" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#555555">Finite barycentric position grid; numerical diagnostic only, not a continuous worst-case proof.</text>',
            "</svg>",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")


def run_experiment(
    resolution: int = 40,
    theta_steps: int = 360,
    output_dir: Path | None = None,
) -> tuple[list[dict[str, float]], Path, Path]:
    """Run the sweep and write CSV and SVG outputs."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "results"
    else:
        output_dir = Path(output_dir)

    records = scan_theta(resolution=resolution, theta_steps=theta_steps)
    csv_path = output_dir / "theta_scan.csv"
    svg_path = output_dir / "theta_scan.svg"
    write_csv(records, csv_path)
    write_svg(records, svg_path)
    return records, csv_path, svg_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan initial heading theta for a straight-ahead strategy in an equilateral triangle."
    )
    parser.add_argument("--resolution", type=int, default=40, help="Barycentric grid resolution (default: 40)")
    parser.add_argument("--theta-steps", type=int, default=360, help="Number of equally spaced headings (default: 360)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: experiments/triangle/results)",
    )
    args = parser.parse_args(argv)

    records, csv_path, svg_path = run_experiment(
        resolution=args.resolution,
        theta_steps=args.theta_steps,
        output_dir=args.output_dir,
    )

    worst = max(records, key=lambda row: row["worst_distance"])
    sample_count = int(records[0]["sample_count"]) if records else 0

    print("Bellman triangle theta scan")
    print(f"Starting positions per theta : {sample_count}")
    print(f"Theta steps                  : {len(records)}")
    print(f"Global sampled worst distance: {worst['worst_distance']:.12f}")
    print(f"Worst theta                  : {worst['theta_deg']:.6f} degrees")
    print(
        "Worst sampled start          : "
        f"({worst['worst_start_x']:.12f}, {worst['worst_start_y']:.12f})"
    )
    print(f"CSV                          : {csv_path}")
    print(f"SVG                          : {svg_path}")
    print("NOTE: This finite grid is not a proof of the continuous minimax value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
