# Research log

## 2026-12-26 — First three-segment candidate for the sharp scalene benchmark

### Triangle

The benchmark vertices are:

- A = (0, 0)
- B = (1, 0)
- C = (0.32, 2.5)

Side lengths:

- AB = 1.000000000
- BC = 2.590829983
- CA = 2.520396794

Interior angles:

- A = 82.70580369 degrees
- B = 74.78367329 degrees
- C = 22.51052302 degrees

The straight-ahead strategy has worst-case distance equal to the triangle
diameter, i.e. the longest side length, approximately 2.590829983.

### Three-segment candidate

A numerical search over three straight segments (two turns) produced this
local-coordinate polyline:

| Vertex | x | y |
|---|---:|---:|
| P0 | 0.00000000 | 0.00000000 |
| P1 | 1.00000008 | 0.00000000 |
| P2 | 0.22582248 | 1.35696530 |
| P3 | -1.98966377 | 0.47819383 |

Segment lengths:

- 1.00000008
- 1.56227583
- 2.38340483

Total path length: approximately 4.94568074.

### Continuous-pose evaluation

The candidate was checked with the translated-containment method in
`src/polyline.py`. The method removes the initial-position variables via
three support half-planes and checks the full heading circle by partitioning
at every support-vertex switch angle. Bisection then estimates the largest
prefix that can still be contained in the triangle.

Recorded evaluation:

- Worst-case first-exit distance: approximately 2.000886177
- Limiting heading witness: approximately 225.319802 degrees
- Limiting initial position witness: approximately (0.73625221, 0.96966100)

The witness path reaches the base vertex B=(1, 0) at the limiting first
contact. The scalar segment/boundary simulator gives the same first-exit
distance for the recorded witness to numerical precision.

Compared with the straight-ahead baseline of 2.590829983, this candidate
reduces the measured worst-case distance by approximately 22.77%.

### Interpretation

This is a checked candidate in the three-segment path family. It is not a
proof that the candidate is the best three-segment path, and it is not a proof
of the best possible escape strategy among all curves. Differential evolution
is a heuristic search. More starts, more path segments, and independent
numerical verification remain useful.


### Four-segment pilot

A separate exploratory differential-evolution pilot added a fourth segment and
a third local heading parameter. Two short runs (15 and 25 generations) did
not improve the best value. The best individual collapsed its fourth segment
to zero length and reproduced the three-segment candidate at approximately
2.00088617.

This is only an optimizer observation. It does not show that four segments
cannot improve the result; it shows that these limited runs did not find such
an improvement.


## 2026-12-27 — GPU-refined three-segment incumbent

A CUDA differential-evolution run on the default triangle used 50 population
members, batch size 32, and terminated successfully after 85 generations and
4,300 candidate evaluations. The best three-segment path was:

| Vertex | x | y |
|---|---:|---:|
| P0 | 0.000000000 | 0.000000000 |
| P1 | 1.000002101 | 0.000000000 |
| P2 | -0.066218869 | 1.861323161 |
| P3 | 0.177873544 | 4.240632811 |

The scalar CPU evaluator rechecked the candidate at 45 bisection iterations
and reported a worst-case first-exit distance of 2.000755869161. The
three-segment candidate is therefore the current numerical incumbent in this
repository. It remains a heuristic result, not a global optimality proof.

A repeated run with GPU batch size 8 returned the same path and distance,
indicating that the batch partition did not change this run's numerical
outcome. This is a reproducibility observation, not a memory-usage benchmark.

## 2026-12-27 — Generalized multi-segment search

The path-parameterization and batched tensor evaluator have been generalized
to three or more segments. For the default triangle, the initial population
embeds the current incumbent exactly: the final leg is divided into equal
collinear subsegments, preserving the same geometric polyline and its
worst-case distance before mutation.

The next experiment is a four-segment CUDA search. It tests whether a genuine
additional turn can improve the current 2.000755869161 incumbent. A result
that retains a zero-length or collinear extra segment should be interpreted
as the optimizer reproducing the lower-dimensional incumbent, not evidence
that the larger family has been exhausted.
