"""N-dimensional geometry: random rotations and affine sampling grids.

Coordinates follow PyTorch's grid convention: normalized to [-1, 1] and listed innermost
dimension first (x, y, z, t), so the output of affine_grid_nd feeds grid_sample_nd directly.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def random_rotation(nd, generator=None, dtype=torch.float32, device=None):
    """A rotation matrix drawn uniformly from SO(nd): QR of a Gaussian matrix, signs fixed so
    the distribution is uniform (Haar) and the determinant +1."""
    a = torch.randn(nd, nd, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.to(dtype=dtype, device=device)


def plane_rotation(nd, axis_a, axis_b, angle, dtype=torch.float32, device=None):
    """Rotation by `angle` (radians) in the plane of two axes, identity elsewhere."""
    m = torch.eye(nd, dtype=torch.float64)
    c, s = torch.cos(torch.tensor(float(angle))), torch.sin(torch.tensor(float(angle)))
    m[axis_a, axis_a], m[axis_a, axis_b], m[axis_b, axis_a], m[axis_b, axis_b] = c, -s, s, c
    return m.to(dtype=dtype, device=device)


def _base_grid(size, align_corners, dtype, device):
    """(*size, nd + 1) homogeneous normalized coordinates, innermost coordinate first."""
    axes = []
    for n in size:
        lin = torch.linspace(-1, 1, n, dtype=dtype, device=device) if n > 1 else torch.zeros(1, dtype=dtype, device=device)
        axes.append(lin if align_corners else lin * (n - 1) / n)
    mesh = torch.meshgrid(*axes, indexing="ij")[::-1]
    return torch.stack([*mesh, torch.ones_like(mesh[0])], -1)


def _affine_grid_generic(theta, size, align_corners):
    B, nd = theta.shape[0], theta.shape[1]
    base = _base_grid(size[2:], align_corners, theta.dtype, theta.device).reshape(1, -1, nd + 1)
    return (base @ theta.transpose(1, 2)).reshape(B, *size[2:], nd)


def affine_grid_nd(theta, size, align_corners=False):
    """torch.nn.functional.affine_grid for any number of dims.

    theta: (B, nd, nd + 1) affine maps acting on normalized coordinates (innermost first);
    size: (B, C, *spatial). Returns (B, *spatial, nd).
    """
    if len(size) - 2 in (2, 3):
        return F.affine_grid(theta, list(size), align_corners=align_corners)
    return _affine_grid_generic(theta, size, align_corners)
