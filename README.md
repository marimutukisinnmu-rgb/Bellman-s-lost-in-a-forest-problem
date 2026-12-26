# Bellman's Lost-in-a-Forest Problem — Sharp Scalene Triangle Research

This repository contains numerical tools for studying escape strategies when
the traveller's initial position and heading are unknown.

## Default research forest

The default triangle is deliberately narrow and scalene:

| Vertex | Coordinates |
|---|---|
| A | (0, 0) |
| B | (1, 0) |
| C | (0.32, 2.5) |

Its interior angles are approximately 82.71°, 74.78°, and 22.51°.
Its side lengths are approximately 1.000000, 2.590830, and 2.520397.
All three sides differ, and the apex at C is sharp.

This is one benchmark shape, not a claim that all scalene triangles behave
alike. Similarity-normalized triangle shapes have two continuous degrees of
freedom. The helper accepts custom apex coordinates, and the geometry
functions accept arbitrary non-degenerate triangle vertices.

## Setup

    python -m pip install -r requirements-dev.txt

## Tests

    python -m pytest -v

## Full heading scan

    python -m experiments.triangle.theta_scan

## Full-circle position-grid convergence

    python -m experiments.triangle.convergence

## Research limitation

The current experiments evaluate straight-ahead motion on finite grids.
Breaking symmetry removes many equivalent cases: different sides, vertices,
and interior angles can produce distinct candidate worst cases. A scan can
help discover candidates, but cannot prove a continuous minimax result or
solve the general scalene-triangle problem.


## Three-segment path optimization

Install the development dependencies, including SciPy, then run:

    python -m experiments.triangle.optimize_path

The path evaluator uses analytic translated-containment constraints to cover
all initial positions and the full heading circle for each fixed polyline
prefix. Differential evolution searches a restricted three-segment path
family. This is numerical research, not a proof of global optimality.

See docs/polyline_minimax_method.md for the mathematical reduction.


## First checked three-segment candidate

For the default sharp scalene triangle, a three-segment candidate was checked
using the continuous-pose containment evaluator:

- Worst-case first-exit distance: approximately 2.000886
- Longest triangle side (straight-ahead baseline): approximately 2.590830
- Path vertices in local coordinates:
  - (0, 0)
  - (1.00000008, 0)
  - (0.22582248, 1.35696530)
  - (-1.98966377, 0.47819383)

This is a reproducible candidate in the three-segment family, not an optimality
proof. The differential-evolution search can be run again with:

    python -m experiments.triangle.optimize_path --maxiter 35 --population 35


## Optional CUDA path evaluation

The optimizer can batch candidate evaluations through PyTorch CUDA while
SciPy keeps the candidate population in host RAM. Only a bounded batch is
transferred to VRAM at a time:

    python -m experiments.triangle.optimize_path --device auto --batch-size 32

Use `--device cpu` to keep the original scalar CPU evaluator, or
`--device cuda` to require CUDA. PyTorch is optional; automatic mode falls
back to CPU if CUDA is unavailable. See
`experiments/triangle/README.md` for details and benchmarking cautions.


## Generalized multi-segment path search

To investigate whether additional turns improve the current three-segment
incumbent, use the generalized optimizer:

    python -m experiments.triangle.optimize_polyline --segments 4 --device cuda --batch-size 8 --maxiter 150 --population 50

The default-triangle initial population includes the current best three-segment
route embedded exactly as a four-segment route by splitting its final straight
leg into two collinear pieces. The same approach works for five or more
segments. The winning candidate is rechecked by the scalar CPU evaluator.
See `experiments/triangle/README.md` for details.
