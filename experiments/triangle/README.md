# Equilateral-triangle experiments

## Initial experiment: heading-angle scan

Run from the repository root:

    python -m experiments.triangle.theta_scan

Defaults:

- Triangle side length: 1
- Starting positions: a deterministic barycentric interior grid with
  --resolution 40 (741 positions)
- Initial heading: 360 equally spaced values from 0 degrees through 359 degrees
- Strategy: walk straight ahead along the unknown initial heading
- Outputs: results/theta_scan.csv and results/theta_scan.svg

For a quicker check:

    python -m experiments.triangle.theta_scan --resolution 12 --theta-steps 60

To change the sampling density:

    python -m experiments.triangle.theta_scan --resolution 80 --theta-steps 720

## Interpretation and limitations

For each sampled heading, the program records the largest exit distance over
the finite set of sampled interior starting positions. It also records the
sampled starting point that attained that maximum.

This is a baseline experiment for the straight-ahead strategy, not an optimizer
over arbitrary paths. The position grid is finite and excludes the boundary;
therefore the reported maximum is not a rigorous continuous worst-case bound.
A denser grid can reveal behavior missed by a coarser grid, but does not turn
the result into a proof.

The strategy path is extended to twice the triangle side length so every
straight ray from an interior point has enough path length to meet the
boundary. The reported distance is the first boundary contact, not the total
length of the deliberately overlong path.
