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
