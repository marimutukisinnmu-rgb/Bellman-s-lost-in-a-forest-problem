# Sharp scalene-triangle experiments

## Default research forest

The default triangle has a narrow apex and three unequal side lengths:

- A = (0, 0)
- B = (1, 0)
- C = (0.32, 2.5)

Its interior angles are approximately:

- angle A: 82.71 degrees
- angle B: 74.78 degrees
- angle C: 22.51 degrees

Its side lengths AB, BC, CA are approximately:

- AB = 1.000000
- BC = 2.590830
- CA = 2.520397

The apex angle at C is deliberately sharp. This benchmark is scalene, so no
non-trivial symmetry identifies its three vertices or sides.

The geometry functions accept arbitrary non-degenerate triangle vertices.
The default apex can be changed from the command line with --apex-x and
--apex-y, or directly in Python by passing a 3x2 NumPy array.

## Full heading scan

Run from the repository root:

    python -m experiments.triangle.theta_scan

Defaults:

- Position grid resolution: 40 (741 strictly interior points)
- Heading: 360 values from 0 degrees through 359 degrees
- Strategy: straight ahead from the unknown initial heading
- Calculation: vectorized ray/edge intersections
- Outputs: results/theta_scan.csv and results/theta_scan.svg

Try a different sharp scalene shape:

    python -m experiments.triangle.theta_scan --apex-x 0.25 --apex-y 3.0

Quick test:

    python -m experiments.triangle.theta_scan --resolution 12 --theta-steps 60

## Full-circle grid convergence

Run:

    python -m experiments.triangle.convergence

The default convergence scan covers the entire heading circle from 0 through
359 degrees in one-degree increments. It compares position-grid resolutions
20, 40, 80, and 160. Outputs are results/theta_convergence.csv and
results/theta_convergence.svg.

Try a different shape:

    python -m experiments.triangle.convergence --apex-x 0.25 --apex-y 3.0

## Research limitation

Breaking the equilateral symmetry creates many distinct relationships between
the three sides, three interior angles, and candidate escape directions. A
single sharp scalene triangle is only one benchmark shape. The present
experiments evaluate straight-ahead motion on finite grids; they do not
optimize arbitrary paths and do not prove a continuous minimax bound or a
globally optimal escape strategy.


## Three-segment path optimization

Run:

    python -m experiments.triangle.optimize_path

This searches paths with three straight segments and two turns. The first
segment is fixed along local +x; the local headings of segments two and three,
plus all three segment lengths, are optimized.

Unlike the earlier theta scan, the path evaluator does not sample initial
positions. It uses translated-path containment in the triangle to eliminate
the unknown initial position. For each fixed path prefix, support-function
switch angles partition the entire heading circle into intervals; trigonometric
feasibility is checked on each interval. Bisection then finds the worst-case
first-exit distance.

The search uses SciPy's differential evolution and may take longer than the
vectorized straight-line scan. Control it with:

    python -m experiments.triangle.optimize_path --maxiter 15 --population 20

Outputs:

- results/three_segment_search.json
- results/three_segment_witness.svg

A checked three-segment seed for the default sharp triangle currently gives a
worst-case distance near 2.000886, compared with a longest side of about
2.590830 for the straight-ahead baseline. This is a candidate in the
three-segment family, not a proof that it is optimal.

For method details, see docs/polyline_minimax_method.md.
