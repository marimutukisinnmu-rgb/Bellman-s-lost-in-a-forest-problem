# Equilateral-triangle experiments

## Initial experiment: vectorized heading-angle scan

Run from the repository root:

    python -m experiments.triangle.theta_scan

Defaults:

- Triangle side length: 1
- Starting positions: a deterministic barycentric interior grid with
  --resolution 40 (741 positions)
- Initial heading: 360 equally spaced values from 0 degrees through 359 degrees
- Strategy: walk straight ahead along the unknown initial heading
- Calculation: vectorized ray/edge intersections using NumPy broadcasting
- Outputs: results/theta_scan.csv and results/theta_scan.svg

For a quick check:

    python -m experiments.triangle.theta_scan --resolution 12 --theta-steps 60

To increase sampling density:

    python -m experiments.triangle.theta_scan --resolution 80 --theta-steps 720

## Interpretation and limitations

For each sampled heading, the program records the largest exit distance over
the finite set of sampled interior starting positions. It also records the
sampled starting point that attained that maximum.

The straight-ray distances are computed directly from ray/segment intersection
equations for all sampled starts and headings in vectorized NumPy operations.
The generic polyline simulator is not called once per sample.

This is a baseline experiment for the straight-ahead strategy, not an optimizer
over arbitrary paths. The position grid is finite and excludes the boundary;
therefore the reported maximum is not a rigorous continuous worst-case bound.
A denser grid can reveal behavior missed by a coarser grid, but does not turn
the result into a proof.

The reported distance is the first boundary contact along the ray, not the
length of an artificially extended path.


## Second experiment: grid convergence near the observed worst case

Run:

    python -m experiments.triangle.convergence

The default experiment scans theta from 235 to 245 degrees in 0.05-degree
increments. It repeats the scan with barycentric position-grid resolutions
20, 40, 80, and 160.

Outputs:

- results/theta_convergence.csv
- results/theta_convergence.svg

The position grids are nested for these resolutions, so with the same angle
grid the sampled maximum should not decrease as resolution increases. Values
that approach 1 are consistent with straight rays passing close to a full
triangle side. This numerical observation is not itself a proof.
