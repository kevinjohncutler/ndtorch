"""N-dimensional filters: separable Gaussian blur and max filter (grey dilation).

Both are separable, so they run as one 1D pass per axis whatever the number of dims; the
dense PyTorch formulations (an N-D kernel through conv2d/3d, max_pool2d/3d) are the reference
candidates up to 3D.
"""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from .dispatch import Op
from .layers import pad_nd


@functools.lru_cache(maxsize=64)
def _gaussian_1d(sigma: float, truncate: float, device: str, dtype: torch.dtype):
    radius = int(truncate * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).to(device=device, dtype=dtype)


_MAX_ROWS = 65535  # CUDA grid limit for the batch of a 1D convolution / pooling call


def _along_axis(x, axis, fn):
    """Apply fn to x viewed as (rows, 1, length) along `axis`, and restore the layout."""
    moved = x.movedim(axis, -1)
    shape = moved.shape
    rows = moved.reshape(-1, 1, shape[-1])
    out = fn(rows) if rows.shape[0] <= _MAX_ROWS else torch.cat([fn(r) for r in rows.split(_MAX_ROWS)])
    return out.reshape(*shape[:-1], out.shape[-1]).movedim(-1, axis)


# ------------------------------------------------------------------------------------------
# Gaussian blur over the spatial dims of (B, C, *spatial)
def _blur_separable(x, sigma, truncate, mode):
    k = _gaussian_1d(sigma, truncate, str(x.device), x.dtype)
    r = (k.numel() - 1) // 2
    for axis in range(2, x.dim()):
        x = _along_axis(x, axis, lambda rows: F.conv1d(pad_nd(rows, ((r, r),), mode), k.view(1, 1, -1)))
    return x


def _blur_dense(x, sigma, truncate, mode):
    k1 = _gaussian_1d(sigma, truncate, str(x.device), x.dtype)
    nd, (B, C) = x.dim() - 2, x.shape[:2]
    k = k1
    for _ in range(nd - 1):
        k = k.unsqueeze(-1) * k1
    r = (k1.numel() - 1) // 2
    conv = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}[nd]
    y = conv(pad_nd(x.reshape(B * C, 1, *x.shape[2:]), r, mode), k.view(1, 1, *k.shape))
    return y.reshape(x.shape)


_blur = Op("gaussian_blur", {"separable": (_blur_separable, lambda *a: True),
                             "dense": (_blur_dense, lambda x, *a: x.dim() - 2 <= 3)})


def gaussian_blur_nd(x, sigma, truncate=4.0, mode="reflect"):
    """Gaussian blur of the spatial dims of x (B, C, *spatial); kernel radius int(truncate*sigma+0.5),
    like scipy.ndimage.gaussian_filter. `mode` is a pad_nd mode (reflect = whole-sample symmetric)."""
    if sigma <= 0:
        return x
    return _blur(x, float(sigma), float(truncate), mode)


# ------------------------------------------------------------------------------------------
# Max filter with a cubic window of odd `size` (stride 1, same size; outside counts as -inf)
def _max_filter_separable(x, size):
    r = size // 2
    for axis in range(2, x.dim()):
        x = _along_axis(x, axis, lambda rows: F.max_pool1d(rows, size, 1, r))
    return x


def _max_filter_torch(x, size):
    return {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}[x.dim() - 2](x, size, 1, size // 2)


_max_filter = Op("max_filter", {"separable": (_max_filter_separable, lambda *a: True),
                                "torch": (_max_filter_torch, lambda x, size: x.dim() - 2 <= 3)})


def max_filter_nd(x, size=3):
    """Grey dilation of (B, C, *spatial) with a size^nd window (size odd)."""
    if size % 2 != 1:
        raise ValueError("size must be odd")
    return _max_filter(x, int(size))
