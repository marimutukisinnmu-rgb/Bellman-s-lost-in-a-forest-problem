"""Batched PyTorch evaluator for three-segment paths.

SciPy keeps the differential-evolution population in host RAM. Candidate
parameters are copied to the selected device in bounded batches; the
continuous-pose feasibility calculation is evaluated in parallel across each
batch. PyTorch is optional: the ordinary CPU evaluator does not need it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .polyline import _validated_triangle_constraints


_TWO_PI = 2.0 * math.pi


def cuda_is_available() -> bool:
    """Return whether an importable PyTorch build can access CUDA."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _torch_module():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for CUDA evaluation; install a CUDA-enabled "
            "PyTorch build that supports your GPU."
        ) from exc
    return torch


def _evaluate_tensor_batch(
    parameters,
    *,
    normals_np: np.ndarray,
    bounds_np: np.ndarray,
    pairs_np: np.ndarray,
    scale: float,
    triangle_diameter: float,
    bisection_iterations: int,
    torch,
):
    """Evaluate one device-resident batch using float64 tensors."""
    device = parameters.device
    dtype = torch.float64
    batch_count = parameters.shape[0]

    lengths = parameters[:, :3]
    headings = torch.stack(
        (
            torch.zeros(batch_count, dtype=dtype, device=device),
            parameters[:, 3],
            parameters[:, 4],
        ),
        dim=1,
    )
    steps = torch.stack(
        (lengths * torch.cos(headings), lengths * torch.sin(headings)),
        dim=2,
    )
    origin = torch.zeros((batch_count, 1, 2), dtype=dtype, device=device)
    endpoints = torch.cat((origin, torch.cumsum(steps, dim=1)), dim=1)
    cumulative = torch.cat(
        (
            torch.zeros((batch_count, 1), dtype=dtype, device=device),
            torch.cumsum(lengths, dim=1),
        ),
        dim=1,
    )
    total_length = lengths.sum(dim=1)

    normals = torch.as_tensor(normals_np, dtype=dtype, device=device)
    bounds = torch.as_tensor(bounds_np, dtype=dtype, device=device)
    pair_indices = torch.as_tensor(pairs_np[:, :3], dtype=torch.long, device=device)
    alpha = torch.as_tensor(pairs_np[:, 3], dtype=dtype, device=device)
    beta = torch.as_tensor(pairs_np[:, 4], dtype=dtype, device=device)
    margin = 1e-10 * scale
    feasibility_tolerance = 1e-11 * scale

    def prefix_geometry(distance):
        """Build five padded vertices and a mask for each path prefix."""
        travelled = torch.clamp(distance[:, None] - cumulative[:, :3], min=0.0)
        travelled = torch.minimum(travelled, lengths)
        fractions = torch.where(
            lengths > 1e-14,
            travelled / torch.clamp(lengths, min=1e-300),
            torch.zeros_like(lengths),
        )
        prefix_endpoint = torch.sum(steps * fractions[:, :, None], dim=1)
        prefix_points = torch.cat((endpoints, prefix_endpoint[:, None, :]), dim=1)
        endpoint_mask = cumulative <= distance[:, None] + 1e-13
        mask = torch.cat(
            (
                endpoint_mask,
                torch.ones((batch_count, 1), dtype=torch.bool, device=device),
            ),
            dim=1,
        )
        return prefix_points, mask

    def fits(prefix_points, point_mask):
        """Test translated containment for every candidate in this batch."""
        # All pairwise equality angles among five points. Switches involving
        # currently inactive vertices merely subdivide intervals.
        pair_first = torch.tensor(
            [0, 0, 0, 0, 1, 1, 1, 2, 2, 3],
            dtype=torch.long,
            device=device,
        )
        pair_second = torch.tensor(
            [1, 2, 3, 4, 2, 3, 4, 3, 4, 4],
            dtype=torch.long,
            device=device,
        )
        differences = prefix_points[:, pair_first] - prefix_points[:, pair_second]
        nx = normals[:, 0]
        ny = normals[:, 1]
        coeff_cos = (
            differences[:, None, :, 0] * nx[None, :, None]
            + differences[:, None, :, 1] * ny[None, :, None]
        )
        coeff_sin = (
            -differences[:, None, :, 1] * nx[None, :, None]
            + differences[:, None, :, 0] * ny[None, :, None]
        )
        roots = torch.remainder(torch.atan2(-coeff_cos, coeff_sin), _TWO_PI)
        other_roots = torch.remainder(roots + math.pi, _TWO_PI)
        switch_angles = torch.cat((roots, other_roots), dim=2).reshape(batch_count, -1)
        switch_angles = torch.where(
            (switch_angles > 1e-11) & (switch_angles < _TWO_PI - 1e-11),
            switch_angles,
            torch.full_like(switch_angles, _TWO_PI),
        )
        breakpoints = torch.cat(
            (
                torch.zeros((batch_count, 1), dtype=dtype, device=device),
                switch_angles,
                torch.full((batch_count, 1), _TWO_PI, dtype=dtype, device=device),
            ),
            dim=1,
        )
        breakpoints = torch.sort(breakpoints, dim=1).values
        low = breakpoints[:, :-1]
        high = breakpoints[:, 1:]
        interval_valid = (high - low) > 1e-10
        midpoint = (low + high) / 2.0

        point_x = prefix_points[:, :, 0]
        point_y = prefix_points[:, :, 1]
        support_cos = (
            point_x[:, None, :] * nx[None, :, None]
            + point_y[:, None, :] * ny[None, :, None]
        )
        support_sin = (
            -point_y[:, None, :] * nx[None, :, None]
            + point_x[:, None, :] * ny[None, :, None]
        )
        scores = (
            support_cos[:, None, :, :] * torch.cos(midpoint)[:, :, None, None]
            + support_sin[:, None, :, :] * torch.sin(midpoint)[:, :, None, None]
        )
        scores = scores.masked_fill(~point_mask[:, None, None, :], -torch.inf)
        active_indices = torch.argmax(scores, dim=3)
        expanded_cos = support_cos[:, None, :, :].expand(-1, midpoint.shape[1], -1, -1)
        expanded_sin = support_sin[:, None, :, :].expand(-1, midpoint.shape[1], -1, -1)
        active_cos = torch.gather(expanded_cos, 3, active_indices[:, :, :, None]).squeeze(3)
        active_sin = torch.gather(expanded_sin, 3, active_indices[:, :, :, None]).squeeze(3)

        i = pair_indices[:, 0]
        j = pair_indices[:, 1]
        k = pair_indices[:, 2]
        a_i, a_j, a_k = active_cos[:, :, i], active_cos[:, :, j], active_cos[:, :, k]
        b_i, b_j, b_k = active_sin[:, :, i], active_sin[:, :, j], active_sin[:, :, k]

        base_limits = bounds - margin
        constant = alpha * base_limits[i] + beta * base_limits[j] - base_limits[k]
        trig_cos = -alpha * a_i - beta * a_j + a_k
        trig_sin = -alpha * b_i - beta * b_j + b_k

        low_expanded = low[:, :, None]
        high_expanded = high[:, :, None]
        values_low = (
            constant[None, None, :]
            + trig_cos * torch.cos(low_expanded)
            + trig_sin * torch.sin(low_expanded)
        )
        values_high = (
            constant[None, None, :]
            + trig_cos * torch.cos(high_expanded)
            + trig_sin * torch.sin(high_expanded)
        )
        minimum = torch.minimum(values_low, values_high)

        stationary = torch.remainder(
            torch.atan2(trig_sin, trig_cos) + math.pi,
            _TWO_PI,
        )
        stationary_inside = (
            (stationary >= low_expanded - 1e-12)
            & (stationary <= high_expanded + 1e-12)
        )
        stationary_clamped = torch.minimum(
            torch.maximum(stationary, low_expanded),
            high_expanded,
        )
        stationary_value = (
            constant[None, None, :]
            + trig_cos * torch.cos(stationary_clamped)
            + trig_sin * torch.sin(stationary_clamped)
        )
        minimum = torch.minimum(
            minimum,
            torch.where(stationary_inside, stationary_value, torch.inf),
        )
        feasible = (minimum <= feasibility_tolerance) & interval_valid[:, :, None]
        return torch.any(feasible, dim=(1, 2))

    full_points = torch.cat((endpoints, endpoints[:, -1:, :]), dim=1)
    full_mask = torch.ones((batch_count, 5), dtype=torch.bool, device=device)
    can_fit_entire_path = fits(full_points, full_mask)
    guaranteed = ~can_fit_entire_path

    low = torch.zeros(batch_count, dtype=dtype, device=device)
    high = total_length.clone()
    for _ in range(bisection_iterations):
        middle = (low + high) / 2.0
        prefix_points, point_mask = prefix_geometry(middle)
        can_fit = fits(prefix_points, point_mask)
        low = torch.where(can_fit, middle, low)
        high = torch.where(can_fit, high, middle)

    penalty = 100.0 * triangle_diameter + total_length
    return torch.where(guaranteed, low, penalty)


def evaluate_parameter_batch(
    parameters: Sequence[Sequence[float]] | np.ndarray,
    triangle: Sequence[Sequence[float]],
    *,
    device: str = "cuda",
    batch_size: int = 128,
    bisection_iterations: int = 30,
) -> np.ndarray:
    """Evaluate candidates in bounded device batches.

    SciPy's NumPy population stays in host RAM. CUDA copies only at most
    batch_size candidates at a time, using pinned host-memory staging where
    available. Float64 keeps the numerical path close to the scalar evaluator.
    """
    values = np.asarray(parameters, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 5:
        raise ValueError("parameters must have shape (candidate_count, 5)")
    if not np.all(np.isfinite(values)):
        raise ValueError("parameters must contain only finite values")
    if np.any(values[:, :3] < 0.0):
        raise ValueError("segment lengths must be non-negative")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or 'cuda'")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if (
        isinstance(bisection_iterations, bool)
        or not isinstance(bisection_iterations, int)
        or bisection_iterations < 1
    ):
        raise ValueError("bisection_iterations must be a positive integer")

    torch = _torch_module()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")

    constraints = _validated_triangle_constraints(triangle)
    vertices = constraints.vertices
    diameter = max(
        float(np.linalg.norm(vertices[i] - vertices[j]))
        for i in range(3)
        for j in range(i + 1, 3)
    )
    pairs = np.asarray(constraints.pairs, dtype=np.float64)
    result = np.empty(len(values), dtype=np.float64)

    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            stop = min(start + batch_size, len(values))
            host = torch.from_numpy(np.ascontiguousarray(values[start:stop]))
            if device == "cuda":
                try:
                    host = host.pin_memory()
                except RuntimeError:
                    # Pinned RAM improves transfer speed but is not required.
                    pass
                device_parameters = host.to(
                    "cuda",
                    non_blocking=bool(host.is_pinned()),
                )
            else:
                device_parameters = host.to("cpu")
            objectives = _evaluate_tensor_batch(
                device_parameters,
                normals_np=constraints.normals,
                bounds_np=constraints.bounds,
                pairs_np=pairs,
                scale=constraints.scale,
                triangle_diameter=diameter,
                bisection_iterations=bisection_iterations,
                torch=torch,
            )
            result[start:stop] = objectives.detach().cpu().numpy()

    return result
