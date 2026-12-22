"""N-dimensional network layers: padding, pooling, upsampling, normalization, convolution.

Each functional op has a generic formulation that works for any number of spatial dims
(reshapes, index_select, reductions) and, where PyTorch has the op (up to 3D), PyTorch's
version as the reference candidate; the dispatcher picks the faster one per shape.
"""
from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _metal, triton_pad
from .conv import conv_nd, ntuple, planned
from .dispatch import Op, always


def _spatial(x):
    return x.dim() - 2


def _torch_handles(max_dims):
    return lambda x, *rest: _spatial(x) <= max_dims


def _fold_leading(x, fn3d):
    """Apply a per-channel 3D op to the last three dims of (B, C, *lead, Z, Y, X) by folding the
    leading spatial dims into the channel axis, then restore them."""
    B, C, *lead = x.shape[:-3]
    y = fn3d(x.reshape(B, -1, *x.shape[-3:]))
    return y.reshape(B, C, *lead, *y.shape[-3:])


def _more_than_3d(x, *rest):
    return _spatial(x) > 3


# ------------------------------------------------------------------------------------------
# Padding
def _pad_index(n, before, after, mode, device):
    """Source index along one axis of length n for each padded position."""
    i = torch.arange(-before, n + after, device=device)
    if mode == "reflect":
        period = 2 * (n - 1)
        i = i.remainder(period) if period else torch.zeros_like(i)
        return torch.where(i >= n, period - i, i)
    if mode == "replicate":
        return i.clamp(0, n - 1)
    if mode == "circular":
        return i.remainder(n)
    raise ValueError(mode)


def _pad_generic(x, pads, mode):
    """pads: ((before, after) per spatial dim), outermost first."""
    if mode == "constant":
        return F.pad(x, [v for b, a in reversed(pads) for v in (b, a)])
    for d, (before, after) in enumerate(pads):
        if before or after:
            axis = 2 + d
            x = x.index_select(axis, _pad_index(x.shape[axis], before, after, mode, x.device))
    return x


def _pad_torch(x, pads, mode):
    return F.pad(x, [v for b, a in reversed(pads) for v in (b, a)], mode=mode)


def _pad_folded(x, pads, mode):
    """PyTorch's 3D padding on the last three dims, index_select on the leading ones."""
    x = _pad_generic(x, tuple(pads[:-3]) + ((0, 0),) * 3, mode)
    return _fold_leading(x, lambda v: _pad_torch(v, pads[-3:], mode))


@functools.lru_cache(maxsize=64)
def _border_rounds(size, pads, mode, device):
    """How padding a grid of `size` by `pads` fills its border, arranged for a bit-reproducible
    adjoint. Returns (where, rounds): `where` holds the flat padded index of every border element,
    and each round (start, stop, sources) says elements where[start:stop] were copied from the
    flat unpadded indices `sources`, which are distinct within a round. A source that fed several
    border elements (next to an edge or a corner) appears once in each of that many rounds."""
    source, border = torch.zeros((), dtype=torch.long), torch.zeros((), dtype=torch.bool)
    for n, (before, after) in zip(size, pads):
        along = torch.arange(n + before + after)
        source = source.unsqueeze(-1) * n + _pad_index(n, before, after, mode, "cpu")
        border = border.unsqueeze(-1) | (along < before) | (along >= before + n)
    where = border.flatten().nonzero().squeeze(1)
    source = source.flatten()[where]
    order = source.argsort(stable=True)
    source, where = source[order], where[order]
    _, counts = source.unique_consecutive(return_counts=True)
    rank = torch.arange(len(source)) - (counts.cumsum(0) - counts).repeat_interleave(counts)
    order = rank.argsort(stable=True)                      # round-major, sources ascending within
    source, where = source[order], where[order]
    stops = torch.bincount(rank).cumsum(0).tolist()
    rounds = [(start, stop, source[start:stop].to(device)) for start, stop in zip([0] + stops, stops)]
    return where.to(device), rounds


def _pad_forward(x, pads, mode):
    return (_pad_torch if _spatial(x) <= 3 else _pad_folded)(x, pads, mode)


def _pad_adjoint(g, pads, mode):
    """Adjoint of _pad_forward: the unpadded core of g plus every border element added onto the
    position it was copied from. PyTorch's GPU backward scatters all of g with racing adds, so a
    position that receives several terms sums them in a different order from run to run. Here
    each add of a round lands on a distinct position, so the order is fixed."""
    size = tuple(length - before - after for length, (before, after) in zip(g.shape[2:], pads))
    out = g[(..., *(slice(before, before + n) for n, (before, _) in zip(size, pads)))].clone()
    where, rounds = _border_rounds(size, pads, mode, g.device)
    border = g.reshape(*g.shape[:2], -1)[:, :, where]
    flat = out.view(*out.shape[:2], -1)
    for start, stop, sources in rounds:
        flat.index_add_(2, sources, border[:, :, start:stop])
    return out


def _pad_adjoint_sliced(g, pads, mode):
    """The same adjoint from slices alone, one axis at a time: nothing but static slicing to trace,
    so torch.compile fuses it with its neighbors and holds no index tables. Each position still
    receives its terms in a fixed order. Run eagerly it makes three full-size passes per axis,
    which is why the table version above exists."""
    for d, (before, after) in enumerate(pads):
        axis, n = 2 + d, g.shape[2 + d] - before - after
        ends = g.narrow(axis, 0, before), g.narrow(axis, before + n, after)
        if mode == "reflect":                                # mirrored about the first and last element
            ends, starts = [e.flip(axis) for e in ends], (1, n - 1 - after)
        elif mode == "replicate":                            # all copies of the first and last element
            ends, starts = [e.sum(axis, keepdim=True) for e in ends], (0, n - 1)
        else:                                                # circular: copies of the far end
            starts = (n - before, 0)
        out = g.narrow(axis, before, n)
        for end, start in zip(ends, starts):
            if end.shape[axis]:
                fill = [0, 0] * (g.dim() - 1 - axis) + [start, n - start - end.shape[axis]]
                out = out + F.pad(end, fill)
        g = out
    return g


# On CUDA with Triton, _PadOrdered runs both directions as single kernels instead (triton_pad.py), bit-identical
# to the functions below, which remain the path everywhere else (CPU, MPS, torch.compile, 1D and above 3D).
# Channels-last (NHWC / NDHWC) padding. PyTorch's reflect and replicate padding read and write channels-first
# only, so a channels-last network paid a full layout copy in and out of every padded convolution (in both
# passes). Here a channels-last tensor is viewed as (B, positions, C) with each position's channels contiguous:
# the forward is one gather of whole channel rows, and the adjoint is the ordered one above on that view, so it
# adds the same terms in the same order (bit-identical to the channels-first adjoint).
def _to_rows(t):
    """(B, C, *spatial) channels-last -> (B, *spatial, C) view (a copy only if t is not channels-last)."""
    return t.permute(0, *range(2, t.dim()), 1).contiguous()


def _from_rows(r):
    """(B, *spatial, C) contiguous -> (B, C, *spatial) channels-last view."""
    return r.permute(0, r.dim() - 1, *range(1, r.dim() - 1))


@functools.lru_cache(maxsize=64)
def _pad_sources(size, pads, mode, device):
    """Flat unpadded index of every position of the padded grid."""
    source = torch.zeros((), dtype=torch.long)
    for n, (before, after) in zip(size, pads):
        source = source.unsqueeze(-1) * n + _pad_index(n, before, after, mode, "cpu")
    return source.flatten().to(device)


def _pad_forward_cl(x, pads, mode):
    B, C, *size = x.shape
    rows = _to_rows(x).view(B, -1, C)
    out = rows.index_select(1, _pad_sources(tuple(size), pads, mode, x.device))
    return _from_rows(out.view(B, *(n + b + a for n, (b, a) in zip(size, pads)), C))


def _pad_adjoint_cl(g, pads, mode):
    B, C, *padded = g.shape
    size = tuple(length - before - after for length, (before, after) in zip(padded, pads))
    rows = _to_rows(g)
    # a copy, always: .contiguous() returned g's own storage when the core slice was already contiguous (pads on
    # the outermost axis only, or size-1 axes), and the index_add_ below then wrote into the incoming gradient
    out = rows[(slice(None), *(slice(before, before + n) for n, (before, _) in zip(size, pads)))].clone(
        memory_format=torch.contiguous_format)
    where, rounds = _border_rounds(size, pads, mode, g.device)
    border = rows.view(B, -1, C)[:, where]
    flat = out.view(B, -1, C)
    for start, stop, sources in rounds:
        flat.index_add_(1, sources, border[:, start:stop])
    return _from_rows(out)


def _is_cl(t):
    from .cudnn_tuned import is_channels_last
    return t.is_cuda and is_channels_last(t)


class _PadOrdered(torch.autograd.Function):
    """PyTorch's padding with the bit-reproducible backward above."""

    @staticmethod
    def forward(ctx, x, pads, mode):
        ctx.pads, ctx.mode = pads, mode
        ctx.cl = _is_cl(x) and not torch.compiler.is_compiling()
        if ctx.cl:
            return (triton_pad.pad_forward if triton_pad.applies(x, pads, mode) else _pad_forward_cl)(x, pads, mode)
        return _pad_forward(x, pads, mode)

    @staticmethod
    def backward(ctx, g):
        if torch.is_grad_enabled():      # double backward: the adjoint must itself be differentiable
            return _PadAdjoint.apply(g, ctx.pads, ctx.mode, ctx.cl), None, None
        # ordinary backward: call the adjoint directly (a nested Function cost ~10% of a step's CPU time eagerly)
        return _PadAdjoint.forward(None, g, ctx.pads, ctx.mode, ctx.cl), None, None


class _PadAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, pads, mode, cl=False):
        if ctx is not None:
            ctx.pads, ctx.mode = pads, mode
        if cl:
            return (triton_pad.pad_adjoint if triton_pad.applies(g, pads, mode) else _pad_adjoint_cl)(g, pads, mode)
        return (_pad_adjoint_sliced if torch.compiler.is_compiling() else _pad_adjoint)(g, pads, mode)

    @staticmethod
    def backward(ctx, gg):
        return _PadOrdered.apply(gg, ctx.pads, ctx.mode), None, None, None


def _pad_ordered(x, pads, mode):
    if torch.compiler.is_compiling():      # an operator, because the compile cache skips graphs with autograd Functions
        from . import _ops
        return _ops.pad(x, [v for p in pads for v in p], mode, _ops.CODE)
    return _PadOrdered.apply(x, pads, mode)


_pad = Op("pad", {"generic": (_pad_generic, always),
                  "torch": (_pad_torch, lambda x, pads, mode: mode == "constant" or _spatial(x) <= 3),
                  "folded": (_pad_folded, _more_than_3d),
                  "ordered": (_pad_ordered, lambda x, pads, mode: mode != "constant")})


def pad_nd(x, padding, mode="constant"):
    """Pad the spatial dims of x (B, C, *spatial). `padding` is an int, one int per dim
    (symmetric), or one (before, after) pair per dim. Modes: constant (zeros), reflect,
    replicate, circular; any number of dims."""
    nd = _spatial(x)
    pads = tuple(p if isinstance(p, (tuple, list)) else (p, p) for p in ntuple(padding, nd))
    mode = {"zeros": "constant"}.get(mode, mode)
    return _pad(x, tuple(tuple(p) for p in pads), mode)


# ------------------------------------------------------------------------------------------
# Max pooling with kernel = stride (non-overlapping windows; trailing remainder dropped)
def _max_pool_generic(x, k):
    nd = _spatial(x)
    B, C = x.shape[:2]
    out = [s // kk for s, kk in zip(x.shape[2:], k)]
    x = x[(..., *(slice(0, o * kk) for o, kk in zip(out, k)))]
    split = [v for o, kk in zip(out, k) for v in (o, kk)]
    windows = x.reshape(B, C, *split).permute(0, 1, *range(2, 2 + 2 * nd, 2), *range(3, 3 + 2 * nd, 2))
    return windows.reshape(B, C, *out, math.prod(k)).max(-1).values  # gradient to one maximum, like PyTorch


def _max_pool_torch(x, k):
    return {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}[_spatial(x)](x, k, k)


def _max_pool_folded(x, k):
    """Max over windows of the leading dims first (one reduction each), then max_pool3d."""
    for d in range(_spatial(x) - 3):
        axis, kk = 2 + d, k[d]
        n = x.shape[axis] // kk
        x = x.narrow(axis, 0, n * kk)
        x = x.reshape(*x.shape[:axis], n, kk, *x.shape[axis + 1:]).max(axis + 1).values
    return _fold_leading(x, lambda v: F.max_pool3d(v, k[-3:], k[-3:]))


_max_pool = Op("max_pool", {"generic": (_max_pool_generic, always),
                            "torch": (_max_pool_torch, _torch_handles(3)),
                            "folded": (_max_pool_folded, _more_than_3d)})


def max_pool_nd(x, kernel_size=2):
    return _max_pool(x, ntuple(kernel_size, _spatial(x)))


# ------------------------------------------------------------------------------------------
# Nearest-neighbor upsampling by integer factors
def _upsample_generic(x, f):
    B, C, *size = x.shape
    expanded = x.reshape(B, C, *[v for s in size for v in (s, 1)])
    expanded = expanded.expand(B, C, *[v for s, ff in zip(size, f) for v in (s, ff)])
    return expanded.reshape(B, C, *[s * ff for s, ff in zip(size, f)])


def _upsample_cl_rows(x, f):
    """Nearest upsampling of a channels-last tensor on its (B, *spatial, C) view: each position's channel row is
    repeated, and the result is channels-last. PyTorch's 3D nearest upsampling reads and writes channels-first only,
    which cost a layout copy of the upsampled tensor in each pass. The backward (of expand) sums each block."""
    B, C, *size = x.shape
    nd = len(size)
    rows = x.permute(0, *range(2, x.dim()), 1).reshape(B, *[v for s in size for v in (s, 1)], C)
    rows = rows.expand(B, *[v for s, ff in zip(size, f) for v in (s, ff)], C)
    rows = rows.reshape(B, *[s * ff for s, ff in zip(size, f)], C)
    return rows.permute(0, nd + 1, *range(1, nd + 1))


def _upsample_torch(x, f):
    return F.interpolate(x, scale_factor=f, mode="nearest")


def _upsample_folded(x, f):
    """PyTorch's 3D nearest upsampling on the last three dims, repeat_interleave on the leading ones."""
    x = _fold_leading(x, lambda v: F.interpolate(v, scale_factor=f[-3:], mode="nearest"))
    for d in range(_spatial(x) - 3):
        x = x.repeat_interleave(f[d], dim=2 + d)
    return x


def _sum_pool(g, f):
    """Sum over blocks of size f: the adjoint of nearest upsampling by f."""
    nd, scale = _spatial(g), math.prod(f)
    if nd <= 3:
        return {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}[nd](g, f, f) * scale
    for d in range(nd - 3):                                  # leading dims: one reduction each
        axis, n = 2 + d, g.shape[2 + d] // f[d]
        g = g.reshape(*g.shape[:axis], n, f[d], *g.shape[axis + 1:]).sum(axis + 1)
    return _fold_leading(g, lambda v: F.avg_pool3d(v, f[-3:], f[-3:])) * math.prod(f[-3:])


class _UpsamplePooled(torch.autograd.Function):
    """PyTorch's nearest upsampling with a sum pool as its backward: every input element's gradient
    is the sum of its own block, taken in a fixed order. PyTorch's 3D backward on Apple GPUs gives
    slightly different sums from run to run."""

    @staticmethod
    def forward(ctx, x, f):
        ctx.f = f
        return (_upsample_torch if _spatial(x) <= 3 else _upsample_folded)(x, f)

    @staticmethod
    def backward(ctx, g):
        return _sum_pool(g, ctx.f), None


def _upsample_pooled(x, f):
    return _UpsamplePooled.apply(x, f)


_upsample = Op("upsample_nearest", {"generic": (_upsample_generic, always),
                                    "torch": (_upsample_torch, _torch_handles(3)),
                                    "folded": (_upsample_folded, _more_than_3d),
                                    "pooled": (_upsample_pooled, always),
                                    "cl_rows": (_upsample_cl_rows, always)})


def upsample_nearest_nd(x, scale_factor=2):
    # Autocast lists nearest upsampling (and the avg-pool adjoint) as fp32 ops, so under AMP an fp16 activation was
    # cast to fp32 before every upsample and stayed fp32 through the add and batch norm after it, then got cast back
    # by the next convolution (1.15x slower steps, 13% more peak memory in a UnetND). Nearest upsampling only copies
    # values, so it is exact in the input's dtype: run it with autocast off.
    with torch.autocast(x.device.type, enabled=False):
        return _upsample(x, ntuple(scale_factor, _spatial(x)))


def global_mean(x):
    """Mean over all spatial dims: (B, C, *spatial) -> (B, C)."""
    return x.mean(tuple(range(2, x.dim())))


# ------------------------------------------------------------------------------------------
# Modules
class ConvNd(nn.Module):
    """nn.Conv{1,2,3}d for 1 to 4 spatial dims (stride 1 and groups 1 on the fast path)."""

    def __init__(self, in_channels, out_channels, kernel_size, dim, padding=0, dilation=1,
                 bias=True, padding_mode="zeros", stride=1, groups=1, device=None, dtype=None):
        super().__init__()
        self.dim, self.stride, self.groups = dim, ntuple(stride, dim), groups
        self.kernel_size = ntuple(kernel_size, dim)
        self.padding, self.dilation = ntuple(padding, dim), ntuple(dilation, dim)
        self.padding_mode = padding_mode
        kw = dict(device=device, dtype=dtype)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size, **kw))
        self.bias = nn.Parameter(torch.empty(out_channels, **kw)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):  # PyTorch's default convolution initialization
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.weight[0].numel())
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        if self.padding_mode != "zeros":
            x = pad_nd(x, self.padding, self.padding_mode)
            return conv_nd(x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)
        return conv_nd(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

    def extra_repr(self):
        return (f"{self.weight.shape[1] * self.groups}, {self.weight.shape[0]}, dim={self.dim}, "
                f"kernel_size={self.kernel_size}, padding={self.padding}, padding_mode={self.padding_mode}")


class _BatchNormTrain(torch.autograd.Function):
    """Training-mode batch norm built only from means, which are accurate on every device.

    On the M5 Max (macOS 27.2.1, PyTorch 2.14.1) MPS variance reductions (torch.var, var_mean,
    and therefore F.batch_norm) intermittently return wrong values, 4x to 20x off at
    (2, 32, 96, 96, 96), while mean and sum stay correct; the M1 Ultra is unaffected. So the
    variance is taken in two passes, mean((x - mean)^2), and the backward is the stable form
        dx = w * invstd * (g - mean(g) - x_hat * mean(g * x_hat)).
    """

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        dims = (0, *range(2, x.dim()))
        mean = x.mean(dims, keepdim=True)
        centered = x - mean
        var = centered.square().mean(dims, keepdim=True)
        invstd = torch.rsqrt(var + eps)
        x_hat = centered * invstd
        ctx.save_for_backward(x_hat, invstd, weight)
        shape = (1, -1) + (1,) * (x.dim() - 2)
        y = x_hat if weight is None else x_hat * weight.view(shape)
        y = y if bias is None else y + bias.view(shape)
        return y, mean.flatten(), var.flatten()

    @staticmethod
    def backward(ctx, g, _mean_grad, _var_grad):
        x_hat, invstd, weight = ctx.saved_tensors
        dims = (0, *range(2, g.dim()))
        shape = (1, -1) + (1,) * (g.dim() - 2)
        g_mean = g.mean(dims, keepdim=True)
        gx_mean = (g * x_hat).mean(dims, keepdim=True)
        scale = invstd if weight is None else invstd * weight.view(shape)
        dx = scale * (g - g_mean - x_hat * gx_mean) if ctx.needs_input_grad[0] else None
        n = g.numel() // g.shape[1]
        dw = (gx_mean.flatten() * n) if ctx.needs_input_grad[1] else None
        db = (g_mean.flatten() * n) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None


def _bn_launch(x):
    B, C = x.shape[:2]
    S = x[0, 0].numel()
    chunks = max(1, min(math.ceil(8 * _metal.gpu_cores() / (B * C)), S // 4096))
    return B, C, S, math.ceil(S / chunks), chunks


def _batch_norm_metal_stats(x, weight, bias, eps):
    """One-pass Welford statistics of a channels-first x in fp32: (4, C) [mean, biased var, scale, shift]."""
    B, C, S, chunk_len, chunks = _bn_launch(x)
    lib, dt = _metal.library("batch_norm"), _metal.DTYPE_NAME[x.dtype]
    partial = torch.empty(B * C, chunks, 3, device=x.device)
    getattr(lib, f"bn_stats_{dt}")(x, partial, S, chunk_len, threads=(chunks * 256, B * C, 1), group_size=(256, 1, 1))
    affine = weight is not None
    w = weight.float().contiguous() if affine else partial  # placeholder buffer when unused
    b = bias.float().contiguous() if affine else partial
    stats = torch.empty(4, C, device=x.device)
    lib.bn_finalize_stats(partial, w, b, stats, B, C, chunks, float(eps), int(affine),
                          threads=(C, 1, 1), group_size=(min(C, 256), 1, 1))
    return stats


def _batch_norm_metal_forward(x, weight, bias, eps):
    """Training-mode batch norm on Metal (kernels/batch_norm.metal): the statistics and a fused affine. Returns y
    and the stats. Registered as ndtorch::batch_norm_metal (see _ops.py)."""
    x = x.contiguous()
    stats = _batch_norm_metal_stats(x, weight, bias, eps)
    (B, C), S = x.shape[:2], x[0, 0].numel()
    lib, dt = _metal.library("batch_norm"), _metal.DTYPE_NAME[x.dtype]
    y = torch.empty_like(x)
    getattr(lib, f"bn_affine_{dt}")(x, stats[2], stats[3], y, S, C, threads=(S, B * C, 1), group_size=(min(256, S), 1, 1))
    _metal.commit()
    return y, stats


def _batch_norm_metal_backward(g, x, stats, eps):
    """Backward of _batch_norm_metal_forward: one reduction pass and one fused elementwise pass.
    Returns dx and fp32 (dweight, dbias)."""
    g, x = g.contiguous(), x.contiguous()
    B, C, S, chunk_len, chunks = _bn_launch(x)
    lib, dt = _metal.library("batch_norm"), _metal.DTYPE_NAME[x.dtype]
    partial = torch.empty(B * C, chunks, 2, device=x.device)
    getattr(lib, f"bn_grad_sums_{dt}")(g, x, stats[0], partial, S, C, chunk_len,
                                        threads=(chunks * 256, B * C, 1), group_size=(256, 1, 1))
    coef = torch.empty(5, C, device=x.device)
    lib.bn_finalize_grads(partial, stats, coef, B, C, chunks, float(B * S), float(eps),
                          threads=(C, 1, 1), group_size=(min(C, 256), 1, 1))
    dx = torch.empty_like(x)
    getattr(lib, f"bn_affine2_{dt}")(g, x, coef[0], coef[1], coef[2], dx, S, C,
                                      threads=(S, B * C, 1), group_size=(min(256, S), 1, 1))
    _metal.commit()
    return dx, coef[3].clone(), coef[4].clone()


def _batch_norm_metal(x, weight, bias, eps):
    """(y, mean, var) through the ndtorch::batch_norm_metal custom op."""
    from . import _ops
    # The kernels read and write channels-first. Convert here, where autograd sees it, so the backward pass gets the same x.
    y, stats = _ops.batch_norm_metal(x.contiguous(), weight, bias, float(eps), _ops.CODE)
    return y, stats[0], stats[1]


def _batch_norm_stable(x, weight, bias, eps):
    return _BatchNormTrain.apply(x, weight, bias, eps)


class _BatchNormMixin:
    """Batch norm whose implementation (PyTorch's, the composite one, or the Metal kernels) is
    chosen by ndtorch.rules.batch_norm. Mixed into subclasses of PyTorch's own batch-norm classes,
    so parameters, buffers, the training flag and isinstance checks are those of the original."""

    def forward(self, x):
        return _batch_norm(x, self)

    def _forward_torch(self, x):
        if x.dim() <= 5:
            return super().forward(x)
        # batch statistics are per channel, so 4D data folds to (B, C, L) for cuDNN's 5-D limit
        return super().forward(x.reshape(x.shape[0], x.shape[1], -1)).view_as(x)

    def _forward_batch_stats(self, x, compute):
        """Normalize with batch statistics from `compute` and update the running statistics
        exactly as PyTorch does in training mode (momentum, unbiased running variance)."""
        self._check_input_dim(x)
        factor = 0.0 if self.momentum is None else self.momentum
        if self.training and self.track_running_stats and self.num_batches_tracked is not None:
            self.num_batches_tracked.add_(1)
            if self.momentum is None:  # cumulative moving average
                factor = 1.0 / float(self.num_batches_tracked)
        y, mean, var = compute(x, self.weight, self.bias, self.eps)
        if self.training and self.track_running_stats:
            n = x.numel() // x.shape[1]
            with torch.no_grad():
                self.running_mean.lerp_(mean.to(self.running_mean.dtype), factor)
                self.running_var.lerp_((var * n / max(n - 1, 1)).to(self.running_var.dtype), factor)
        return y


class BatchNorm1d(_BatchNormMixin, nn.BatchNorm1d):
    pass


class BatchNorm2d(_BatchNormMixin, nn.BatchNorm2d):
    pass


class BatchNorm3d(_BatchNormMixin, nn.BatchNorm3d):
    pass


class BatchNormNd(_BatchNormMixin, nn.modules.batchnorm._BatchNorm):
    """BatchNorm over (B, C, *spatial) for any number of spatial dims (the 4D case)."""

    def _check_input_dim(self, x):
        if x.dim() < 3:
            raise ValueError(f"expected (B, C, *spatial), got {tuple(x.shape)}")


class Upsample(nn.Upsample):
    """nn.Upsample that routes nearest-neighbor upsampling by whole factors through ndtorch."""

    def forward(self, x):
        f = self.scale_factor
        if self.mode != "nearest" or self.size is not None or f is None:
            return super().forward(x)
        f = tuple(f) if isinstance(f, (tuple, list)) else (f,) * _spatial(x)
        if any(v != int(v) for v in f):
            return super().forward(x)
        return _upsample(x, tuple(int(v) for v in f))


class _ConvMixin:
    """nn.Conv{1,2,3}d whose convolution goes through ndtorch.conv_nd; everything else (parameters,
    padding modes, repr, isinstance) is the PyTorch class's own."""

    def _conv_forward(self, input, weight, bias):
        if isinstance(self.padding, str) or not planned(input, weight):
            # 'same' / 'valid' padding, or a pass nothing is differentiated through (inference, a
            # no-gradient pass in training): PyTorch's layer as it is, at PyTorch's cost, unless a
            # measured plan is already known for this exact shape (cudnn_tuned, metal_tuned)
            if (input.is_cuda or input.is_mps) and not isinstance(self.padding, str):
                y = self._known_forward(input, weight, bias)
                if y is not None:
                    return y
            return super()._conv_forward(input, weight, bias)
        if self.padding_mode != "zeros":
            x = _pad(input, tuple(zip(self.padding, self.padding)), self.padding_mode)
            return conv_nd(x, weight, bias, self.stride, 0, self.dilation, self.groups)
        return conv_nd(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def _known_forward(self, input, weight, bias):
        # Under torch.compile the no-gradient forward is PyTorch's convolution (forward_if_known never
        # answers while compiling). Return before touching cudnn-frontend: its nanobind calls break the
        # graph, which split the network into one Dynamo frame per layer, hit the recompile limit, and
        # left some layers compiled and others eager depending on what an earlier model had compiled.
        if self.groups != 1 or any(v != 1 for v in self.stride) or (input.is_mps and input.dim() < 5):
            return None
        if torch.compiler.is_compiling():
            return self._known_cudnn_forward_traced(input, weight, bias) if input.is_cuda else None
        from . import conv, cudnn_tuned
        if input.is_cuda and not cudnn_tuned.available():
            return None
        if self.padding_mode != "zeros":
            x = F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = (0,) * (input.dim() - 2)
        else:
            x, padding = input, tuple(self.padding)
        y = conv._known_forward(x, weight, bias, padding, tuple(self.dilation))
        if y is None and x is not input:      # already padded: finish with PyTorch's convolution
            return conv.forward_torch(x, weight, bias, padding, tuple(self.dilation))
        return y


def _known_cudnn_forward_traced(self, input, weight, bias):
    """The no-gradient forward under torch.compile: the measured plan through the opaque ndtorch::conv_forward op
    when one is saved for this exact problem (decided at trace time by cudnn_tuned.has_known_plan, so nothing here
    breaks the graph), else PyTorch's convolution. Without this, compiled symmetry passes ran PyTorch's exact fp32
    convolution, several times slower in 3D than the measured Triton forward."""
    from . import _ops, conv, cudnn_tuned
    if not cudnn_tuned.available():
        return None
    if self.padding_mode != "zeros":
        x = F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode)
        padding = (0,) * (input.dim() - 2)
    else:
        x, padding = input, tuple(self.padding)
    dilation = tuple(self.dilation)
    w, b = weight, bias
    if torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        x, w, b = x.to(dt), w.to(dt), None if b is None else b.to(dt)
    index = x.device.index if x.device.index is not None else 0
    if not cudnn_tuned.has_known_plan(index, x.dtype, bool(torch.backends.cudnn.allow_tf32), cudnn_tuned._deterministic(),
                                      tuple(x.shape), tuple(w.shape), padding, dilation):
        return conv.forward_torch(x, w, b, padding, dilation) if x is not input else None
    return _ops.conv_forward("cudnn", x, w, b, list(padding), list(dilation))


_ConvMixin._known_cudnn_forward_traced = _known_cudnn_forward_traced


class Conv1d(_ConvMixin, nn.Conv1d):
    pass


class Conv2d(_ConvMixin, nn.Conv2d):
    pass


class Conv3d(_ConvMixin, nn.Conv3d):
    pass


def _uses_batch_stats(x, m):
    return m.training or m.running_mean is None


def _metal_batch_norm_ok(x, m):
    return (_uses_batch_stats(x, m) and x.device.type == "mps" and _metal.available()
            and x.dtype in _metal.DTYPE_NAME and x.dim() >= 3)


_batch_norm = Op("batch_norm", {
    "torch": (lambda x, m: m._forward_torch(x), always),
    "stable": (lambda x, m: m._forward_batch_stats(x, _batch_norm_stable), _uses_batch_stats),
    "metal": (lambda x, m: m._forward_batch_stats(x, _batch_norm_metal), _metal_batch_norm_ok)})


class MaxPoolNd(nn.Module):
    def __init__(self, kernel_size=2):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x):
        return max_pool_nd(x, self.kernel_size)


class UpsampleNearestNd(nn.Module):
    def __init__(self, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        return upsample_nearest_nd(x, self.scale_factor)
