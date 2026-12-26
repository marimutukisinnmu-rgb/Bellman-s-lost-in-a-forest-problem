# Triangle-forest experiments

## Research forest

The default example is a scalene triangle with:

- A = (0, 0)
- B = (1, 0)
- C = (0.35, 0.8)

The side lengths AB, BC, CA are approximately 1.000000, 1.030776, and
0.873212. The three side lengths are pairwise different.

The geometry and intersection routines accept arbitrary non-degenerate
triangle vertices. To test a different shape from Python, pass a 3x2 NumPy
array to scan_theta or scan_convergence. The command-line interface also
supports changing the apex coordinates with --apex-x and --apex-y.

The old equilateral triangle helper remains available for comparisons, but
the default experiments now use the scalene triangle.

## Full heading scan

Run from the repository root:

    python -m experiments.triangle.theta_scan

Defaults:

- Position grid resolution: 40 (741 strictly interior points)
- Heading: 360 values from 0 degrees through 359 degrees
- Strategy: straight ahead from the unknown initial heading
- Calculation: vectorized ray/edge intersections
- Outputs: results/theta_scan.csv and results/theta_scan.svg

Try another scalene shape:

    python -m experiments.triangle.theta_scan --apex-x 0.2 --apex-y 0.9

Quick test:

    python -m experiments.triangle.theta_scan --resolution 12 --theta-steps 60

## Grid convergence

Run:

    python -m experiments.triangle.convergence

The convergence experiment now scans the full heading circle at one-degree
increments by default, rather than reusing a narrow angle window from the
equilateral experiment. It compares position-grid resolutions 20, 40, 80.
Outputs are results/theta_convergence.csv and results/theta_convergence.svg.

Try another scalene shape:

    python -m experiments.triangle.convergence --apex-x 0.2 --apex-y 0.9

## What this experiment does not solve

A scalene triangle has no threefold rotational symmetry. The three side
lengths and three interior angles differ, so worst-case configurations that
were equivalent in a symmetric triangle may become distinct. This creates
many more geometric cases to investigate.

The present code evaluates only the straight-ahead strategy over finite grids
of starting positions and headings. It does not optimize arbitrary paths and
does not prove a continuous worst-case bound or a globally optimal escape
strategy. The full-angle scan is a way to discover candidate difficult
directions without assuming the equilateral triangle's special angles remain
relevant.
