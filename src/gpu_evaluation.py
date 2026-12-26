"""Batched PyTorch evaluator for three-segment paths.

SciPy keeps the differential-evolution population in host RAM. Candidate
parameters are copied to the selected device in bounded batches; the
continuous-pose feasibility calculation is evaluated in parallel across each
batch. PyTorch is an optional dependency: the ordinary CPU evaluator does not
need it.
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
    vertices: np.ndarray,
    normals_np: np.ndarray,
    bounds_np: np.ndarray,
    pairs_np: np.ndarray,
    scale: float,
    triangle_diameter: float,
    bisection_iterations: int,
    torch,
):
    """Evaluate one device-resident batch; inputs use float64 throughout."""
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
        (torch.zeros((batch_count, 1), dtype=dtype, device=device),
         torch.cumsum(lengths, dim=1)),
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

    # Every fixed-prefix path is represented by its original four vertices
    # plus its current endpoint. The mask removes vertices beyond the prefix.
    def prefix_geometry(distance):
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
            (endpoint_mask, torch.ones((batch_count, 1), dtype=torch.bool, device=device)),
            dim=1,
        )
        return prefix_points, mask

    def fits(prefix_points, point_mask):
        # Pairwise support-switch angles for all five points and three edge
        # normals. Extra switches from inactive vertices only subdivide an
        # interval; they do not change the feasibility result.
        pair_first = torch.tensor(
            [0, 0, 0, 0, 1, 1, 1, 2, 2, 3], dtype=torch.long, device=device
        )
        pair_second = torch.tensor(
            [1, 2, 3, 4, 2, 3, 4, 3, 4, 4], dtype=torch.long, device=device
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

        # Coefficients of n dot R(theta) p for every path vertex.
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
        active_cos = torch.gather(
            support_cos[:, None, :, :].expand(-1, midpoint.shape[1], -1, -1),
            3,
            active_indices[:, :, :, None],
        ).squeeze(3)
        active_sin = torch.gather(
            support_sin[:, None, :, :].expand(-1, midpoint.shape[1], -1, -1),
            3,
            active_indices[:, :, :, None],
        ).squeeze(3)

        i, j, k = pair_indices[:, 0], pair_indices[:, 1], pairindices[:, 2]
        a_i, a_j, a_k = active_cos[:, :, i], active_cos[:, :, j], active_cos[:, :, k]
ÚKÚÚÈHXÝ]WÜÚ[ÎWKXÝ]WÜÚ[ÎKXÝ]WÜÚ[Î×B\ÙWÛ[Z]ÈHÝ[ÈHX\Ú[ÛÛÝ[H[H
\ÙWÛ[Z]ÖÚWH
È]H
\ÙWÛ[Z]ÖÚHH\ÙWÛ[Z]ÖÚ×BY×ØÛÜÈHX[H
WÚHH]H
WÚ
ÈWÚÂY×ÜÚ[HX[H
ÚHH]H
Ú
ÈÚÂÝ×Ù^[YHÝÖÎÛWBYÚÙ^[YHYÚÎÛWB[Y\×ÛÝÈH
ÛÛÝ[ÓÛKÛKB
ÈY×ØÛÜÈ
ÜÚÛÜÊÝ×Ù^[Y
B
ÈY×ÜÚ[
ÜÚÚ[Ý×Ù^[Y
B
B[Y\×ÚYÚH
ÛÛÝ[ÓÛKÛKB
ÈY×ØÛÜÈ
ÜÚÛÜÊYÚÙ^[Y
B
ÈY×ÜÚ[
ÜÚÚ[YÚÙ^[Y
B
BZ[[][HHÜÚZ[[][J[Y\×ÛÝË[Y\×ÚYÚ
BÝ][Û\HHÜÚ[XZ[\ÜÚ][Y×ÜÚ[Y×ØÛÜÊH
ÈX]KÕÓ×ÔJBÝ][Û\WÚ[ÚYHH

Ý][Û\HHÝ×Ù^[YHYKLLB	
Ý][Û\HHYÚÙ^[Y
ÈYKLLB
BÝ][Û\WØÛ[\YHÜÚZ[[][JÜÚX^[][JÝ][Û\KÝ×Ù^[Y
KYÚÙ^[Y
BÝ][Û\WÝ[YHH
ÛÛÝ[ÓÛKÛKB
ÈY×ØÛÜÈ
ÜÚÛÜÊÝ][Û\WØÛ[\Y
B
ÈY×ÜÚ[
ÜÚÚ[Ý][Û\WØÛ[\Y
B
BZ[[][HHÜÚZ[[][JZ[[][KÜÚÚ\JÝ][Û\WÚ[ÚYKÝ][Û\WÝ[YKÜÚ[K
BX\ÚXHH
Z[[][HHX\ÚX[]WÝÛ\[ÙJH	[\[Ý[YÎÛWB]\ÜÚ[JX\ÚXK[OJKJB[ÛX\ÚÈHÜÚÛ\Ê
]ÚØÛÝ[
K\O]ÜÚÛÛ]XÙOY]XÙJB[ÜÚ[ÈHÜÚØ]

[Ú[Ë[Ú[ÖÎLNJK[OLB
B[ÛX\ÚÈHÜÚØ]

[ÛX\ÚËÜÚÛ\Ê
]ÚØÛÝ[JK\O]ÜÚÛÛ]XÙOY]XÙJJK[OLK
BØ[Ù]Ù[\WÜ]H]Ê[ÜÚ[Ë[ÛX\ÚÊBÝX\[YYHØ[Ù]Ù[\WÜ]ÝÈHÜÚ\ÜÊ]ÚØÛÝ[\OY\K]XÙOY]XÙJBYÚHÝ[Û[ÝÛÛJ
BÜÈ[[ÙJ\ÙXÝ[ÛÚ]\][ÛÊNZYHH
ÝÈ
ÈYÚ
HÈY^ÜÚ[ËÚ[ÛX\ÚÈHY^ÙÙ[ÛY]JZYJBØ[Ù]H]ÊY^ÜÚ[ËÚ[ÛX\ÚÊBÝÈHÜÚÚ\JØ[Ù]ZYKÝÊBYÚHÜÚÚ\JØ[Ù]YÚZYJB[[HHL
X[ÛWÙX[Y]\
ÈÝ[Û[Ý]\ÜÚÚ\JÝX\[YYÝË[[JBY][X]WÜ\[Y]\Ø]Ú
\[Y]\ÎÙ\]Y[ÙVÔÙ\]Y[ÙVÙØ]WH\^KX[ÛNÙ\]Y[ÙVÔÙ\]Y[ÙVÙØ]WK
]XÙNÝHÝYH]ÚÜÚ^N[HL\ÙXÝ[ÛÚ]\][ÛÎ[HÌHO\^N]\ØXÝ]H[Y\ÈÜH]ÚÙË\ÙYÛY[\[Y]\XÝÜËØ[Y]H\^\È[XZ[[[TKÔØÚTHÜÝY[[ÜKÛHÛXÙ\ÈÙ][ÜÝ]ÚÜÚ^XØ[Y]\È\H[Ù\YÈH]XÙKÕQH[Ù\Â\ÙH[YÜÝ[Y[[ÜHÝYÚ[ÈÚ\HÝ\ÜYØ]\È[[[Û[ÂÝ^HÛÜÙHÈHØØ[\][X]ÜÜÈ[Y\XØ[Z][Ü[Y\ÈH\Ø\^J\[Y]\Ë\O[Ø]
BY[Y\Ë[HOHÜ[Y\ËÚ\VÌWHOHNZ\ÙH[YQ\Ü\[Y]\È]\Ý]HÚ\H
Ø[Y]WØÛÝ[JHBYÝ[
\Ù[]J[Y\ÊJNZ\ÙH[YQ\Ü\[Y]\È]\ÝÛÛZ[ÛH[]H[Y\ÈBY[J[Y\ÖÎ×H
NZ\ÙH[YQ\ÜÙYÛY[[ÝÈ]\ÝHÛ[YØ]]HBY]XÙHÝ[ÈÜHÝYHNZ\ÙH[YQ\ÜÙ[XÝY]XÙH\ÈÝÜHÜÝYHBY\Ú[Ý[ÙJ]ÚÜÚ^KÛÛ
HÜÝ\Ú[Ý[ÙJ]ÚÜÚ^K[ÿÿÿor batch_size < 1:
        raise ValueError"]ÚÜÚ^H]\ÝHHÜÚ]]H[YÙ\BY
\Ú[Ý[ÙJ\ÙXÝ[ÛÚ]\][ÛËÛÛ
BÜÝ\Ú[Ý[ÙJ\ÙXÝ[ÛÚ]\][ÛË[
BÜ\ÙXÝ[ÛÚ]\][ÛÈB
NZ\ÙH[YQ\Ü ¦&6V7FöåöFW&Föç2×W7B&R÷6FfRçFVvW"" ¢F÷&6Ò÷F÷&6öÖöGVÆR¢bFWf6RÓÒ&7VF"æBæ÷BF÷&6æ7VFæ5öfÆ&ÆR ¢&6R'VçFÖTW'&÷"$5TDv2&WVW7FVBÂ'WBF÷&6æ7VFæ5öfÆ&ÆR2fÇ6R" ¢6öç7G&çG2Ò÷fÆFFVE÷G&ævÆUö6öç7G&çG2G&ævÆR¢fW'F6W2Ò6öç7G&çG2çfW'F6W0¢6FU÷fV7F÷'2Òçç&öÆÂfW'F6W2ÂÓÂ3ÓÒfW'F6W0¢FÖWFW"ÒfÆöBçæÖçæÆæÆrææ÷&Ò6FU÷fV7F÷'2Â3Ó¢FÖWFW"ÒÖ¢FÖWFW"À¢fÆöBçæÆæÆrææ÷&ÒfW'F6W5³ÒÒfW'F6W5³ÒÀ¢fÆöBçæÆæÆrææ÷&ÒfW'F6W5³ÒÒfW'F6W5³%ÒÀ¢fÆöBçæÆæÆrææ÷&ÒfW'F6W5³%ÒÒfW'F6W5³ÒÀ¢¢'2Òçæ6'&6öç7G&çG2ç'2ÂGGSÖçæfÆöCcB¢&W7VÇBÒçæV×GÆVâfÇVW2ÂGGSÖçæfÆöCcB ¢vFF÷&6ææõöw&B ¢f÷"7F'Bâ&ævRÂÆVâfÇVW2Â&F6÷6¦R ¢7F÷ÒÖâ7F'B²&F6÷6¦RÂÆVâfÇVW2¢÷7BÒF÷&6æg&öÕöçV×çæ66öçFwV÷W6'&fÇVW5·7F'C§7F÷Ò¢bFWf6RÓÒ&7VF# ¢÷7BÒ÷7BçåöÖVÖ÷'¢FWf6U÷&ÖWFW'2Ò÷7BçFò&7VF"Âæöåö&Æö6¶æsÕG'VR¢VÇ6S ¢FWf6U÷&ÖWFW'2Ò÷7BçFò&7R"¢ö&¦V7FfW2ÒöWfÇVFU÷FVç6÷%ö&F6¢FWf6U÷&ÖWFW'2À¢fW'F6W3×fW'F6W2À¢æ÷&ÖÇ5öçÖ6öç7G&çG2ææ÷&ÖÇ2À¢&÷VæG5öçÖ6öç7G&çG2æ&÷VæG2À¢'5öç×'2À¢66ÆSÖ6öç7G&çG2ç66ÆRÀ¢G&ævÆUöFÖWFW#ÖFÖWFW"À¢&6V7FöåöFW&Föç3Ö&6V7FöåöFW&Föç2À¢F÷&6×F÷&6À¢¢&W7VÇE·7F'C§7F÷ÒÒö&¦V7FfW2æFWF6æ7RæçV× ¢&WGW&â&W7VÇ@ ÿÿÿ