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


### Optional batched CUDA evaluation

The differential-evolution population remains in SciPy/NumPy host memory.
When CUDA is selected, the objective evaluates a batch of candidates with
PyTorch tensors on the GPU. Only up to the configured batch size is copied to
VRAM at once; ordinary host-memory transfers are used to avoid an extra pinned-memory allocation. The numeric
evaluation uses float64 to stay close to the existing scalar evaluator.

A CUDA-enabled PyTorch installation is optional. The default device is
`auto`: it selects CUDA when PyTorch reports an available CUDA device and
otherwise falls back to the original CPU evaluator.

Run explicitly on CUDA:

    python -m experiments.triangle.optimize_path --device cuda --batch-size 32 --maxiter 35 --population 35

Useful controls:

- `--device auto`: select CUDA when available, otherwise CPU.
- `--device cpu`: force the original scalar CPU evaluator.
- `--device cuda`: require CUDA; fail rather than silently falling back.
- `--batch-size 32`: transfer and evaluate at most 32 candidates per GPU batch. Lower it if VRAM is constrained; raise it only after benchmarking.

SciPy keeps the population and optimizer state in system RAM; the GPU stores
only the current evaluation batch and its temporary tensors. This does not
reserve or deliberately fill all system RAM. CUDA mode uses vectorized,
generation-wide (deferred) population updates, so its search trajectory can
differ from the CPU mode even with the same random seed.

GPU acceleration is not guaranteed to be faster on every card. This evaluator
uses float64, and the GTX 960 has limited double-precision throughput. Compare
wall-clock time and final candidate quality against `--device cpu` before
choosing a default for long runs. The scalar CPU evaluator remains available
as the independent final re-check for the reported best candidate.


## Arbitrary-segment polyline optimization

The generalized optimizer can search paths with three or more straight
segments. Unlike the original three-segment command, the number of lengths and
turns is configurable. For the default triangle, its initial population
contains the current best three-segment route represented as the same
geometric route with the final leg split into equal collinear pieces.

Run a four-segment search:

    python -m experiments.triangle.optimize_polyline --segments 4 --device cuda --batch-size 8 --maxiter 150 --population 50

Try five segments:

    python -m experiments.triangle.optimize_polyline --segments 5 --device cuda --batch-size 8 --maxiter 150 --population 50

Output files are named `4_segment_search.json` and
`4_segment_witness.svg` (or the corresponding segment count). The best
candidate is always re-evaluated by the original scalar CPU evaluator at a
higher bisection count before it is written.

The search is still heuristic. A four-segment search that fails to beat the
three-segment incumbent does not prove that additional turns cannot help.
