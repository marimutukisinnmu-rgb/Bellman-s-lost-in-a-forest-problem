# Methodology: continuous-pose evaluation of a polyline

## Problem being evaluated

Let T be a fixed convex triangle, P be a prescribed polyline in the
traveller's local coordinate system, p an unknown initial position, and theta
an unknown global orientation. The travelled curve in the forest is

    p + R(theta) P(s).

For a fixed candidate path, the evaluator seeks the supremum of first-boundary
contact distances over every interior p and every theta.

## Eliminate the unknown initial position

Write the triangle as the intersection of its three outward-normal
half-planes:

    n_i dot x <= b_i,  i = 0, 1, 2,

where each n_i is a unit outward normal.

For a path prefix Q, a translated and rotated copy lies in the triangle iff
there is a p satisfying

    n_i dot p <= b_i - max(q in Q) n_i dot R(theta) q.

For a fixed theta these are three half-plane constraints in the unknown
two-dimensional translation p. Their intersection is nonempty iff at least
one pairwise boundary-line intersection satisfies the third constraint.

This removes the need to sample initial positions.

## Eliminate heading sampling for a fixed prefix

For any fixed path point q,

    n dot R(theta) q = A cos(theta) + B sin(theta).

A side's active support vertex changes only when two such sinusoidal
expressions are equal. Each equality has at most two roots on the full circle.
Collecting these roots for all three sides partitions [0, 2*pi] into finitely
many intervals.

Within each interval, each side has a fixed active support vertex. For each
pair of triangle half-planes, the remaining feasibility condition becomes

    C + A cos(theta) + B sin(theta) <= 0.

Its minimum on an interval is found by checking the interval endpoints and
the possible interior minimum. Thus the fixed-prefix containment test covers
all headings continuously rather than using a theta grid.

## Recover the worst-case distance

Containment of path prefixes is monotone in prefix length: if a prefix cannot
fit, no longer prefix can fit. Bisection finds the largest prefix length for
which some translation and rotation can still keep the path strictly inside.
This is the supremum of first-boundary-contact distances, up to floating-point
tolerance and bisection precision.

A small inward clearance is used to avoid treating a path that merely touches
the boundary as still safely inside.

## Current optimization scope

The optimizer searches five parameters:

- three non-negative segment lengths;
- the local direction of segment two;
- the local direction of segment three.

The first segment is fixed along local +x because the unknown global rotation
theta already accounts for overall rotation. This gives a three-segment,
two-turn polyline.

Differential evolution is a numerical heuristic. It does not prove the best
three-segment path, and it does not prove the best path among all possible
curves. The result is a candidate and a reproducible numerical benchmark.

## Validation requirements

- Compare the continuous-pose evaluator's witness with the scalar
  first-exit simulator.
- Check a straight segment slightly longer than the triangle diameter; its
  worst-case first-exit distance should approach the diameter.
- Re-evaluate optimized candidates with a larger bisection count.
- Keep numerical optimization separate from mathematical proof.


## Batched PyTorch CUDA evaluator

An optional batched evaluator mirrors the fixed-prefix support-function test
with float64 PyTorch tensors. Differential evolution still owns its NumPy
population in host RAM. For each vectorized objective call, candidate slices
are transferred to CUDA in batches, evaluated in parallel, then only their
scalar objective values are copied back. Pinned host-memory staging is used
when the runtime supports it.

This keeps the VRAM footprint bounded independently of the total population
size. The batch size is a transfer/working-set limit, not the population size.
The CPU implementation remains the fallback and is also used to re-check the
best candidate at higher bisection precision.

CUDA mode uses SciPy's vectorized objective and deferred generation updates.
That changes the evolutionary update schedule from CPU mode's immediate
updates, so identical seeds do not imply identical search paths or results.
GPU speedup must be measured: float64 workloads can be relatively slow on
consumer GPUs with limited double-precision throughput.

The CUDA evaluator is an implementation of the same numerical feasibility
conditions, not an interval-arithmetic or formal proof certificate. Compare
its CPU-device test results with known scalar-evaluator cases and independently
re-evaluate every selected candidate with the scalar evaluator.


## Variable segment count

For n straight segments, the local path is parameterized by n non-negative
lengths and n-1 local headings. The first heading is fixed to zero because the
unknown global orientation is already quantified by the evaluator. The
resulting parameter dimension is 2n-1.

The generalized tensor evaluator pads a prefix with all n+1 vertices and its
current endpoint. Pairwise support-switch angles among these points partition
the heading circle; inactive future vertices are masked when selecting each
side's active support vertex. Extra breakpoints caused by inactive vertices
only subdivide intervals and do not change the active-support feasibility test.

For the default triangle, the multi-segment optimizer seeds its population
with the current three-segment incumbent embedded exactly in the larger
parameterization: its final leg is split into equal collinear pieces. This
provides a known candidate baseline for four- and higher-segment searches.
The best candidate is subsequently checked by the scalar CPU evaluator.
