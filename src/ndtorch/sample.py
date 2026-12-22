"""N-dimensional grid_sample: sample (B, C, *spatial) at continuous coordinates, any number of dims.

Same contract as torch.nn.functional.grid_sample: `grid` is (B, *out, nd) with normalized
coordinates in [-1, 1], listed innermost dimension first (x, y, z, t), and modes
'bilinear' (multilinear in N-D) and 'nearest', padding modes 'zeros', 'border' and
'reflection', and align_corners. Gradients flow to both the input and the grid.

The generic version visits the 2^nd corners of each sample's cell and gathers from a
channels-last view of the input; PyTorch's grid_sample is the reference candidate up to 3D.
"""
from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F

from . import _metal
from .dispatch import Op, always

_MODES = {"bilinear": 0, "nearest": 1}
_PADDINGS = {"zeros": 0, "border": 1, "reflection": 2}


def _unnormalize(coord, size, align_corners):
    if align_corners:
        return (coord + 1) * 0.5 * (size - 1)
    return ((coord + 1) * size - 1) * 0.5


def _reflect(coord, size, align_corners):
    """Reflect coordinates into the valid range, as grid_sample's 'reflection' padding does."""
    lo, span = (0.0, size - 1.0) if align_corners else (-0.5, float(size))
    if span <= 0:
        return torch.zeros_like(coord)
    c = (coord - lo).abs()
    flips = torch.floor(c / span)
    extra = c - flips * span
    c = torch.where(flips.remainder(2) == 0, extra, span - extra) + lo
    return c.clamp(0, size - 1)


def _source_coords(grid, sizes, padding_mode, align_corners):
    """Pixel coordinates per spatial dim (outermost first), padding applied."""
    coords = []
    for d, size in enumerate(sizes):  # grid lists the innermost dim first
        c = _unnormalize(grid[..., len(sizes) - 1 - d], size, align_corners)
        if padding_mode == "border":
            c = c.clamp(0, size - 1)
        elif padding_mode == "reflection":
            c = _reflect(c, size, align_corners)
        coords.append(c)
    return coords


def _gather(flat, index):
    """flat: (B, P, C); index: (B, Q) -> (B, Q, C)."""
    return flat.gather(1, index.unsqueeze(-1).expand(-1, -1, flat.shape[-1]))


def _scatter_exact(values, index, size):
    """Sum values (B, C, Q) into `size` slots per channel by index (B, Q), bit-reproducibly.

    A float scatter-add lets values bound for the same slot add concurrently, so its rounding
    depends on thread timing (PyTorch's gather and grid_sample backward on every GPU). Integer
    addition has no rounding and so no order: the values are scaled to fixed point (the largest
    one to about 2^40, less when that many values could overflow 63 bits in one slot), added
    as int64, and scaled back. Anything smaller than 2^-40 of the largest value is dropped,
    which is below what a float32 sum of the same values resolves."""
    B, C, Q = values.shape
    bits = min(40, 62 - math.ceil(math.log2(max(Q, 2))))
    v = values.float()
    scale = torch.exp2(bits - torch.log2(v.abs().amax().clamp_min(1e-30)).ceil())
    fixed = (v * scale).round().to(torch.int64)
    total = torch.zeros(B, C, size, device=values.device, dtype=torch.int64)
    total.scatter_add_(2, index.unsqueeze(1).expand(B, C, Q), fixed)
    return (total.to(torch.float32) / scale).to(values.dtype)


class _GatherDeterministic(torch.autograd.Function):
    """_gather, flat (B, P, C) at index (B, Q), with the bit-reproducible backward above."""

    @staticmethod
    def forward(ctx, flat, index):
        ctx.save_for_backward(index)
        ctx.slots = flat.shape[1]
        return _gather(flat, index)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        return _scatter_exact(grad.transpose(1, 2), index, ctx.slots).transpose(1, 2), None


def _grid_sample_deterministic(x, grid, mode, padding_mode, align_corners):
    """The generic sampler with the bit-reproducible gather backward."""
    return _grid_sample_generic(x, grid, mode, padding_mode, align_corners, gather=_GatherDeterministic.apply)


# ------------------------------------------------------------------------------------------
# take_nd: values at whole-voxel positions (nearest sampling without the grid convention)
def _take_torch(flat, index):
    """flat: (B, C, P); index: (B, Q) -> (B, C, Q)."""
    return flat.gather(2, index.unsqueeze(1).expand(-1, flat.shape[1], -1))


class _TakeExact(torch.autograd.Function):
    """_take_torch with the bit-reproducible backward."""

    @staticmethod
    def forward(ctx, flat, index):
        ctx.save_for_backward(index)
        ctx.slots = flat.shape[2]
        return _take_torch(flat, index)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        return _scatter_exact(grad, index, ctx.slots), None


_take = Op("take", {"torch": (_take_torch, always), "exact": (_TakeExact.apply, always)})


def take_nd(x, positions):
    """x (B, C, *spatial) at whole-voxel positions (B, nd, *out), one coordinate channel per
    spatial axis in axis order, clamped to the grid. Returns (B, C, *out), differentiable in x.
    Many positions may name the same voxel; see rules.take for when the backward is made
    bit-reproducible."""
    B, C, *size = x.shape
    index = torch.zeros((), dtype=torch.long, device=x.device)
    for axis, n in enumerate(size):
        # nan_to_num: clamp keeps NaN and NaN.long() is out of range (a device-side assert on CUDA)
        index = index * n + torch.nan_to_num(positions[:, axis], nan=0.0).clamp(0, n - 1).long()
    out = _take(x.reshape(B, C, -1), index.reshape(B, -1))
    return out.reshape(B, C, *positions.shape[2:])


def _grid_sample_generic(x, grid, mode, padding_mode, align_corners, gather=_gather):
    B, C, *sizes = x.shape
    out_shape = grid.shape[1:-1]
    g = grid.reshape(B, -1, len(sizes)).to(x.dtype if x.is_floating_point() else torch.float32)
    coords = _source_coords(g, sizes, padding_mode, align_corners)
    strides = [1] * len(sizes)
    for d in range(len(sizes) - 2, -1, -1):
        strides[d] = strides[d + 1] * sizes[d + 1]
    flat = x.reshape(B, C, -1).transpose(1, 2)  # (B, P, C)

    if mode == "nearest":
        idx = [torch.round(c) for c in coords]  # round half to even, like grid_sample
        valid = torch.stack([(i >= 0) & (i <= s - 1) for i, s in zip(idx, sizes)]).all(0)
        # NaN coordinates: invalid (comparisons are false), and indexed at 0 rather than at NaN.long(), which is out
        # of range on CUDA (a device-side assert); PyTorch's grid_sample gives 0 there too
        index = sum(torch.nan_to_num(i, nan=0.0).clamp(0, s - 1).long() * st for i, s, st in zip(idx, sizes, strides))
        out = torch.where(valid.unsqueeze(-1), gather(flat, index), 0)
    elif mode == "bilinear":
        lower = [torch.floor(c) for c in coords]
        frac = [c - l for c, l in zip(coords, lower)]  # carries the gradient to the grid
        out = 0
        for corner in itertools.product((0, 1), repeat=len(sizes)):
            weight, index, valid = 1, 0, None
            for d, bit in enumerate(corner):
                i = lower[d] + bit
                weight = weight * (frac[d] if bit else 1 - frac[d])
                ok = (i >= 0) & (i <= sizes[d] - 1)
                valid = ok if valid is None else valid & ok
                index = index + torch.nan_to_num(i, nan=0.0).clamp(0, sizes[d] - 1).long() * strides[d]
            w = torch.where(valid, weight, 0)       # a NaN weight times a False mask would still be NaN
            out = out + gather(flat, index) * w.unsqueeze(-1)
    else:
        raise ValueError(f"mode {mode!r}")
    return out.transpose(1, 2).reshape(B, C, *out_shape)


def _metal_params(x, samples, mode, padding_mode, align_corners):
    sizes = list(x.shape[2:]) + [1] * (4 - (x.dim() - 2))
    return _metal.int32([x.shape[0], x.shape[1], samples, _MODES[mode], _PADDINGS[padding_mode],
                         int(align_corners), *sizes], x.device)


def _grid_sample_metal_forward(x, grid, mode, padding_mode, align_corners):
    """Metal kernels (kernels/grid_sample.metal); fp32 coordinates, input dtype preserved.
    Registered as ndtorch::grid_sample_metal (see _ops.py)."""
    B, C, nd = x.shape[0], x.shape[1], x.dim() - 2
    g = grid.reshape(B, -1, nd).float().contiguous()
    x = x.contiguous()
    params = _metal_params(x, g.shape[1], mode, padding_mode, align_corners)
    out = torch.empty(B, C, g.shape[1], device=x.device, dtype=x.dtype)
    getattr(_metal.library("grid_sample"), f"grid_sample_forward_{_metal.DTYPE_NAME[x.dtype]}_{nd}d")(
        x, g, out, params, threads=(g.shape[1], B, 1), group_size=(256, 1, 1))
    _metal.commit()
    return out.view(B, C, *grid.shape[1:-1])


def _grid_sample_metal_backward(grad_out, x, grid, mode, padding_mode, align_corners, want_grid):
    B, C, nd = x.shape[0], x.shape[1], x.dim() - 2
    g = grid.reshape(B, -1, nd).float().contiguous()
    x = x.contiguous()
    params = _metal_params(x, g.shape[1], mode, padding_mode, align_corners)
    grad_in = torch.zeros(B, C, x[0, 0].numel(), device=x.device, dtype=torch.float32)
    grad_grid = torch.empty_like(g)
    getattr(_metal.library("grid_sample"), f"grid_sample_backward_{_metal.DTYPE_NAME[x.dtype]}_{nd}d")(
        x, g, grad_out.reshape(B, C, -1).contiguous(), grad_in, grad_grid, params, int(want_grid),
        threads=(g.shape[1], B, 1), group_size=(256, 1, 1))
    _metal.commit()
    return grad_in.to(x.dtype).view_as(x), grad_grid.view(grid.shape).to(grid.dtype)


def _grid_sample_metal(x, grid, mode, padding_mode, align_corners):
    from . import _ops  # noqa: F401  (registers the ops)
    return torch.ops.ndtorch.grid_sample_metal(x, grid, mode, padding_mode, bool(align_corners))


def _metal_ok(x, grid, mode, padding_mode, align_corners):
    return (_metal.available() and x.device.type == "mps" and grid.device.type == "mps"
            and x.dtype in _metal.DTYPE_NAME and 1 <= x.dim() - 2 <= 4)


def _grid_sample_torch(x, grid, mode, padding_mode, align_corners):
    return F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)


def _torch_ok(x, grid, mode, padding_mode, align_corners):
    return x.dim() in (4, 5)


_grid_sample = Op("grid_sample", {"generic": (_grid_sample_generic, always),
                                  "deterministic": (_grid_sample_deterministic, always),
                                  "torch": (_grid_sample_torch, _torch_ok),
                                  "metal": (_grid_sample_metal, _metal_ok)})


def grid_sample_nd(input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    """torch.nn.functional.grid_sample for any number of spatial dims (see module docstring)."""
    if grid.shape[-1] != input.dim() - 2:
        raise ValueError(f"grid has {grid.shape[-1]} coordinates for {input.dim() - 2} spatial dims")
    return _grid_sample(input, grid, mode, padding_mode, bool(align_corners))
