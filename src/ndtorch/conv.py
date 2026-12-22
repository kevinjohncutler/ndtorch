"""N-dimensional convolution (1 to 4 spatial dims) with Metal kernels for Apple GPUs.

The three passes of a stride-1 convolution (forward, input gradient, weight gradient) are
written as shifted matrix products on a padded grid; see kernels/shifted_conv.metal for the
derivation. This module builds those operands, and also provides the PyTorch versions of each
pass (PyTorch's own ops up to 3D, a sum of 3D convolutions in 4D) so the dispatcher can pick
whichever is faster for a given shape.
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import _metal

MAX_DIMS = 4


def ntuple(v, nd):
    return v if type(v) is tuple else tuple(v) if isinstance(v, (tuple, list)) else (v,) * nd


# ------------------------------------------------------------------------------------------
# Geometry of the shifted formulation
@dataclass(frozen=True)
class Geometry:
    """Where a stride-1 convolution's operands sit on the zero-padded input grid."""

    in_size: tuple
    kernel_size: tuple
    padding: tuple
    dilation: tuple

    @property
    def grid(self):
        return tuple(s + 2 * p for s, p in zip(self.in_size, self.padding))

    @property
    def out_size(self):
        return tuple(g - (k - 1) * d for g, k, d in zip(self.grid, self.kernel_size, self.dilation))

    @property
    def positions(self):
        return math.prod(self.grid)

    @property
    def shifts(self):
        """Flat offset of every kernel tap on the grid, taps in weight (row-major) order."""
        strides = [math.prod(self.grid[d + 1:]) for d in range(len(self.grid))]
        return [sum(t * d * s for t, d, s in zip(tap, self.dilation, strides))
                for tap in itertools.product(*(range(k) for k in self.kernel_size))]

    @property
    def x_len(self):
        return self.positions + max(self.shifts)

    def _interior(self, origin):
        """Index of the in_size box at `origin` (per dim) inside the grid."""
        return tuple(slice(o, o + n) for o, n in zip(origin, self.in_size))

    def pack_input(self, x):
        """(B, C, *in_size) -> channels-last padded grid (B, x_len, C), in one copy."""
        B, C = x.shape[:2]
        X = x.new_zeros(B, self.x_len, C)
        grid = X[:, :self.positions].view(B, *self.grid, C)
        grid[(slice(None), *self._interior(self.padding))] = x.movedim(1, -1)
        return X

    def embed(self, t):
        """(B, O, *out_size) -> (B, O, positions), placed at the origin of the grid, in one copy."""
        B, O = t.shape[:2]
        G = t.new_zeros(B, O, self.positions)
        G.view(B, O, *self.grid)[(..., *(slice(0, o) for o in self.out_size))] = t
        return G

    def crop(self, y):
        """(B, O, positions) on the grid -> (B, O, *out_size)."""
        B, O = y.shape[:2]
        return y.reshape(B, O, *self.grid)[(..., *(slice(0, o) for o in self.out_size))]

    def shift_table(self, device):
        return _shift_table(self, str(device))

    def params(self, c, o, chunk_len=0, chunks=1):
        return _metal.int32([c, o, len(self.shifts), self.positions, self.x_len, chunk_len, chunks],
                            device="mps")


@functools.lru_cache(maxsize=256)
def _shift_table(geo, device):
    return _metal.int32(geo.shifts, device)


def _geometry(x_or_size, kernel_size, padding, dilation):
    size = tuple(x_or_size.shape[2:]) if torch.is_tensor(x_or_size) else tuple(x_or_size)
    nd = len(size)
    return Geometry(size, ntuple(kernel_size, nd), ntuple(padding, nd), ntuple(dilation, nd))


# ------------------------------------------------------------------------------------------
# Metal passes
def _forward_tile(o):
    return (32, 128) if o <= 32 else (64, 128)


def forward_metal(x, weight, bias=None, padding=0, dilation=1):
    geo = _geometry(x, weight.shape[2:], padding, dilation)
    B, C, O = x.shape[0], x.shape[1], weight.shape[0]
    BO, BQ = _forward_tile(O)
    W = weight.reshape(O, C, -1).permute(2, 0, 1).contiguous()  # (taps, O, C)
    Y = torch.empty(B, O, geo.positions, device=x.device, dtype=x.dtype)
    kernel = getattr(_metal.library("shifted_conv"), f"shifted_forward_{_metal.DTYPE_NAME[x.dtype]}_{BO}x{BQ}_4")
    kernel(W, geo.pack_input(x), geo.shift_table(x.device), Y, geo.params(C, O),
           threads=(math.ceil(geo.positions / BQ) * 128, math.ceil(O / BO), B), group_size=(128, 1, 1))
    _metal.commit()
    y = geo.crop(Y)
    return y if bias is None else y + bias.view(1, -1, *(1,) * (x.dim() - 2))


def input_grad_metal(grad_out, weight, in_size, padding=0, dilation=1):
    """The forward of grad_out with the flipped, transposed kernel."""
    nd = grad_out.dim() - 2
    k, p, d = weight.shape[2:], ntuple(padding, nd), ntuple(dilation, nd)
    pad_t = tuple(dd * (kk - 1) - pp for kk, pp, dd in zip(k, p, d))
    assert min(pad_t) >= 0, "padding larger than the kernel reach"
    w_t = weight.transpose(0, 1).flip(tuple(range(2, 2 + nd)))
    dx = forward_metal(grad_out, w_t, None, pad_t, d)
    assert tuple(dx.shape[2:]) == tuple(in_size)
    return dx


def _wgrad_tile(o, c):
    return (32 if o <= 32 else 64), (32 if c <= 32 else 64)


def weight_grad_metal(x, grad_out, kernel_size, padding=0, dilation=1, chunks=None):
    geo = _geometry(x, kernel_size, padding, dilation)
    assert tuple(grad_out.shape[2:]) == geo.out_size, "stride 1 only"
    B, C, O = x.shape[0], x.shape[1], grad_out.shape[1]
    BO, BC = _wgrad_tile(O, C)
    taps = len(geo.shifts)
    tiles = taps * math.ceil(C / BC) * math.ceil(O / BO)
    if chunks is None:  # several threadgroups per GPU core; each chunk >= 1024 positions
        chunks = max(1, min(math.ceil(4 * _metal.gpu_cores() / (tiles * B)), geo.positions // 1024))
    chunk_len = math.ceil(geo.positions / chunks)
    chunks = math.ceil(geo.positions / chunk_len)
    partial = torch.empty(B * chunks, O, C, taps, device=x.device, dtype=torch.float32)
    kernel = getattr(_metal.library("shifted_conv"), f"shifted_wgrad_{_metal.DTYPE_NAME[x.dtype]}_{BO}x{BC}_4")
    kernel(geo.embed(grad_out), geo.pack_input(x), geo.shift_table(x.device), partial,
           geo.params(C, O, chunk_len, chunks),
           threads=(taps * math.ceil(C / BC) * 128, math.ceil(O / BO), B * chunks), group_size=(128, 1, 1))
    _metal.commit()
    dw = partial.sum(0) if partial.shape[0] > 1 else partial[0]
    return dw.to(x.dtype).reshape(O, C, *geo.kernel_size)


# ------------------------------------------------------------------------------------------
# 3D forward, 3x3x3 kernels, stride 1, dilation 1, NCDHW in and out, three Metal algorithms.
# Not dispatched by default (rules.py is untouched); call conv3d_forward_metal directly.
#   "direct": one thread per 4 outputs along W times 4 output channels, read straight from NCDHW
#             (kernels/conv3d_direct.metal). For 1 to 4 input channels (first layers).
#   "smm":    implicit GEMM on simdgroup_matrix 8x8 with the input halo staged in threadgroup
#             memory straight from NCDHW (kernels/conv3d_direct.metal). For narrow layers.
#   "mpp":    PyTorch's own algorithm (MPP convolution2d per depth tap), with a channels-last copy
#             of x by one tiled-transpose kernel and the DHWIO weights cached per parameter
#             version (kernels/conv3d_forward.metal). The op needs channels-contiguous input:
#             a strided NCDHW view gives wrong results, so the copy cannot be skipped.
# Measured on the M1 Ultra only; the "auto" choice below follows
# those numbers and may be wrong on chips with matrix units (M5), where MPP is far faster.
MPP_TILES = ((32, 8, 8, 2), (32, 16, 8, 4), (16, 16, 8, 2), (64, 8, 8, 2), (8, 32, 8, 2))
SMM_TILES = ("2224_16_8", "1422_16_8", "1442_16_8", "2224_32_8", "1422_32_8")
DIRECT_TILES = ((4, 4), (4, 2), (8, 4))


def _weight_cache(fn):
    """Cache fn(weight) per weight tensor and its _version (in-place updates invalidate it)."""
    from torch.utils.weak import WeakIdKeyDictionary
    store = WeakIdKeyDictionary()

    def get(weight, cache=True):
        if not cache:
            return fn(weight)
        hit = store.get(weight)
        if hit is None or hit[0] != weight._version:
            hit = (weight._version, fn(weight))
            store[weight] = hit
        return hit[1]
    return get


@_weight_cache
def _dhwio(weight):
    """(O, C, KD, KH, KW) -> contiguous (KD, KH, KW, C, O), the layout MPP convolution2d reads."""
    return weight.detach().permute(2, 3, 4, 1, 0).contiguous()


@_weight_cache
def _smm_weights(weight):
    """(O, C, 3, 3, 3) -> fp32 (27, Op, Cp), zero-padded so Op % 64 == 0 and Cp % 16 == 0."""
    O, C = weight.shape[:2]
    w = weight.new_zeros(27, -(-O // 64) * 64, -(-C // 16) * 16, dtype=torch.float32)
    w[:, :O, :C] = weight.detach().reshape(O, C, 27).permute(2, 0, 1)
    return w


@functools.lru_cache(maxsize=512)
def _int32_const(*v):
    return _metal.int32(v, "mps")


def _out_size(x, padding):
    pad = ntuple(padding, 3)
    out = tuple(s + 2 * p - 2 for s, p in zip(x.shape[2:], pad))
    assert min(out) > 0, "output would be empty"
    return pad, out


def _bias_arg(bias, x):
    return x if bias is None else bias.to(x.dtype).contiguous()


def to_channels_last_metal(x):
    """(B, C, *spatial) -> contiguous (B, *spatial, C), one tiled-transpose kernel."""
    B, C = x.shape[:2]
    S = math.prod(x.shape[2:])
    if C == 1:
        return x.contiguous().reshape(B, *x.shape[2:], 1)
    y = torch.empty(B, *x.shape[2:], C, device=x.device, dtype=x.dtype)
    kernel = getattr(_metal.library("conv3d_direct"), f"to_channels_last_{_metal.DTYPE_NAME[x.dtype]}")
    kernel(x.contiguous(), y, _int32_const(C, S), threads=(math.ceil(S / 32) * 32, math.ceil(C / 32) * 8, B),
           group_size=(32, 8, 1))
    return y


def conv3d_direct_metal(x, weight, bias=None, padding=0, *, tile=(4, 4)):
    """Direct kernel, tile = (OB output channels, R outputs along W) per thread."""
    OB, R = tile
    pad, out = _out_size(x, padding)
    x, weight = x.contiguous(), weight.contiguous()
    B, C, D, H, W = x.shape
    O = weight.shape[0]
    w_tiles = math.ceil(out[2] / R)
    y = torch.empty(B, O, *out, device=x.device, dtype=x.dtype)
    kernel = getattr(_metal.library("conv3d_direct"), f"conv3d_direct_{_metal.DTYPE_NAME[x.dtype]}_{OB}_{R}")
    kernel(x, weight, y, _int32_const(C, O, D, H, W, *out, *pad, w_tiles), _bias_arg(bias, weight),
           _int32_const(int(bias is not None)),
           threads=(math.ceil(w_tiles * out[1] / 128) * 128, math.ceil(O / OB), B * out[0]),
           group_size=(128, 1, 1))
    return y


def conv3d_smm_metal(x, weight, bias=None, padding=0, *, tile=None, cache_weight=True):
    """simdgroup_matrix implicit GEMM, tile = "{WO}{WQ}{SO}{SQ}_{TW}_{CK}" from SMM_TILES."""
    pad, out = _out_size(x, padding)
    x = x.contiguous()
    B, C, D, H, W = x.shape
    O = weight.shape[0]
    tile = tile or ("1422_16_8" if O <= 16 else "2224_16_8")
    (WO, WQ, SO, SQ), TW = (int(ch) for ch in tile[:4]), int(tile.split("_")[1])
    BO, TH, NT = WO * SO * 8, WQ * SQ * 8 // TW, WO * WQ * 32
    wt = _smm_weights(weight, cache_weight)
    w_tiles, h_tiles = math.ceil(out[2] / TW), math.ceil(out[1] / TH)
    y = torch.empty(B, O, *out, device=x.device, dtype=x.dtype)
    kernel = getattr(_metal.library("conv3d_direct"), f"conv3d_smm_{_metal.DTYPE_NAME[x.dtype]}_{tile}")
    kernel(x, wt, y, _int32_const(C, O, D, H, W, *out, *pad, wt.shape[2], wt.shape[1], w_tiles, h_tiles),
           _bias_arg(bias, x), _int32_const(int(bias is not None)),
           threads=(math.ceil(O / BO) * NT, w_tiles * h_tiles, B * out[0]), group_size=(NT, 1, 1))
    return y


def conv3d_mpp_metal(x, weight, bias=None, padding=0, *, tile=(32, 8, 8, 2), cache_weight=True):
    """MPP convolution2d per depth tap, tile = (BO, BW, BH, simdgroups) from MPP_TILES."""
    pad, out = _out_size(x, padding)
    BO, BW, BH, NSG = tile
    B, C, D, H, W = x.shape
    O = weight.shape[0]
    xl = to_channels_last_metal(x)
    wt = _dhwio(weight, cache_weight)
    y = torch.empty(B, O, *out, device=x.device, dtype=x.dtype)
    h_tiles = math.ceil(out[1] / BH)
    name = f"conv3d_mpp_{_metal.DTYPE_NAME[x.dtype]}_{BO}x{BW}x{BH}_{NSG}_{'nobias' if bias is None else 'bias'}"
    kernel = getattr(_metal.library("conv3d_forward"), name)
    kernel(xl, wt, y, _int32_const(C, O, D, H, W, *out, *pad, 3, h_tiles), _bias_arg(bias, x),
           threads=(math.ceil(O / BO) * 32 * NSG, math.ceil(out[2] / BW), B * out[0] * h_tiles),
           group_size=(32 * NSG, 1, 1))
    return y


def conv3d_algorithm(C, O):
    """The "auto" choice, from M1 Ultra measurements (see the module comment above)."""
    if C <= 4 or (C <= 16 and O <= 8):
        return "direct"
    return "smm" if C <= 16 or not _metal.tensor_ops() else "mpp"


def conv3d_forward_metal(x, weight, bias=None, padding=0, *, algorithm="auto", tile=None, cache_weight=True):
    """F.conv3d(x, weight, bias, padding=padding) for 3x3x3 kernels, stride 1, dilation 1, on Apple
    GPUs (fp32 or fp16, NCDHW). Deterministic: fixed summation order, no atomics; fp32 accumulation.
    algorithm: "auto", "direct", "smm", or "mpp"; tile: that algorithm's tile, else its default.
    cache_weight=False rebuilds the weight copy (smm, mpp) on every call, as in training."""
    assert x.dim() == 5 and tuple(weight.shape[2:]) == (3, 3, 3), "3x3x3 kernels only"
    assert x.device.type == "mps" and x.dtype in (torch.float32, torch.float16) and weight.dtype == x.dtype
    assert weight.shape[1] == x.shape[1], "groups=1 only"
    B, C = x.shape[:2]
    O = weight.shape[0]
    assert x.numel() < 2**31 and B * O * math.prod(x.shape[2:]) < 2**31, "int32 indexing"
    if algorithm == "auto":
        algorithm = conv3d_algorithm(C, O)
    run = {"direct": conv3d_direct_metal, "smm": conv3d_smm_metal, "mpp": conv3d_mpp_metal}[algorithm]
    kw = {} if tile is None else {"tile": tile}
    if algorithm != "direct":
        kw["cache_weight"] = cache_weight
    y = run(x, weight, bias, padding, **kw)
    _metal.commit()
    return y


# ------------------------------------------------------------------------------------------
# The same shifted formulation on any device, with each tap's GEMM handed to torch.bmm
# (cuBLAS on CUDA) on a strided view of the packed input: no copies per tap.
def forward_shifted(x, weight, bias=None, padding=0, dilation=1):
    geo = _geometry(x, weight.shape[2:], padding, dilation)
    B, C, O = x.shape[0], x.shape[1], weight.shape[0]
    X = geo.pack_input(x)                                      # (B, x_len, C)
    W = weight.reshape(O, C, -1).permute(2, 0, 1)              # (taps, O, C)
    P = geo.positions
    Y = torch.zeros(B, O, P, device=x.device, dtype=torch.float32)  # accumulate taps in fp32
    for t, s in enumerate(geo.shifts):                          # Y (B, O, P) += W_t (O, C) @ X_t^T (C, P)
        Y += torch.matmul(W[t], X[:, s:s + P].transpose(1, 2))
    y = geo.crop(Y).to(x.dtype)
    return y if bias is None else y + bias.view(1, -1, *(1,) * (x.dim() - 2))


def input_grad_shifted(grad_out, weight, in_size, padding=0, dilation=1):
    nd = grad_out.dim() - 2
    k, p, d = weight.shape[2:], ntuple(padding, nd), ntuple(dilation, nd)
    pad_t = tuple(dd * (kk - 1) - pp for kk, pp, dd in zip(k, p, d))
    return forward_shifted(grad_out, weight.transpose(0, 1).flip(tuple(range(2, 2 + nd))), None, pad_t, d)


def weight_grad_shifted(x, grad_out, kernel_size, padding=0, dilation=1):
    geo = _geometry(x, kernel_size, padding, dilation)
    C, O = x.shape[1], grad_out.shape[1]
    X = geo.pack_input(x)                                      # (B, x_len, C)
    G = geo.embed(grad_out)                                    # (B, O, P)
    P = geo.positions
    dw = torch.stack([torch.bmm(G, X[:, s:s + P]).sum(0, dtype=torch.float32) for s in geo.shifts], -1)
    return dw.to(x.dtype).reshape(O, C, *geo.kernel_size)                             # (O, C, *kernel)


# ------------------------------------------------------------------------------------------
# PyTorch passes (any device). 4D is a sum of 3D convolutions over the leading kernel axis.
_TORCH_CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
_TORCH_INPUT_GRAD = {1: torch.nn.grad.conv1d_input, 2: torch.nn.grad.conv2d_input, 3: torch.nn.grad.conv3d_input}
_TORCH_WEIGHT_GRAD = {1: torch.nn.grad.conv1d_weight, 2: torch.nn.grad.conv2d_weight, 3: torch.nn.grad.conv3d_weight}


def _fold_leading(x, start, length):
    """(B, C, T, *rest) slice [start, start+length) of T, folded into batch: (B*length, C, *rest)."""
    B, C = x.shape[:2]
    return x[:, :, start:start + length].transpose(1, 2).reshape(B * length, C, *x.shape[3:])


def _unfold_leading(y, B):
    return y.reshape(B, -1, *y.shape[1:]).transpose(1, 2)


def forward_torch(x, weight, bias=None, padding=0, dilation=1):
    nd = x.dim() - 2
    if nd in _TORCH_CONV:
        return _TORCH_CONV[nd](x, weight, bias, padding=padding, dilation=dilation)
    p, d = ntuple(padding, nd), ntuple(dilation, nd)
    xp = F.pad(x, (0, 0) * (nd - 1) + (p[0], p[0]))
    T = xp.shape[2] - d[0] * (weight.shape[2] - 1)
    y = sum(F.conv3d(_fold_leading(xp, i * d[0], T), weight[:, :, i], padding=p[1:], dilation=d[1:])
            for i in range(weight.shape[2]))
    y = _unfold_leading(y, x.shape[0])
    return y if bias is None else y + bias.view(1, -1, *(1,) * nd)


def input_grad_flipped_torch(grad_out, weight, in_size, padding=0, dilation=1):
    """The input gradient as PyTorch's (fast) forward convolution with the flipped, transposed kernel."""
    nd = grad_out.dim() - 2
    k, p, d = weight.shape[2:], ntuple(padding, nd), ntuple(dilation, nd)
    pad_t = tuple(dd * (kk - 1) - pp for kk, pp, dd in zip(k, p, d))
    return forward_torch(grad_out, weight.transpose(0, 1).flip(tuple(range(2, 2 + nd))), None, pad_t, d)


def input_grad_torch(grad_out, weight, in_size, padding=0, dilation=1):
    nd = grad_out.dim() - 2
    if nd in _TORCH_INPUT_GRAD:
        return _TORCH_INPUT_GRAD[nd]((grad_out.shape[0], weight.shape[1], *in_size), weight, grad_out,
                                     padding=padding, dilation=dilation)
    return input_grad_flipped_torch(grad_out, weight, in_size, padding, dilation)


def _same_padding(kernel_size, padding, dilation):
    """Padding that keeps the size ('same'), and how much to zero-pad grad_out to reach it."""
    same = tuple(d * (k - 1) // 2 for k, d in zip(kernel_size, dilation))
    return same, tuple(s - p for s, p in zip(same, padding))


def _same_ok(kernel_size, padding, dilation):
    """Odd kernels with padding below 'same' (e.g. Omnipose's reflect-pad-then-convolve)."""
    return all(k % 2 == 1 and p <= d * (k - 1) // 2 for k, p, d in zip(kernel_size, padding, dilation)) \
        and any(p < d * (k - 1) // 2 for k, p, d in zip(kernel_size, padding, dilation))


def input_grad_same_torch(grad_out, weight, in_size, padding=0, dilation=1):
    """The input gradient as the 'same'-padded problem: grad_out zero-padded to the input size.

    Exact: the extra border of grad_out is zero. Measured on the GTX 1070 with Omnipose's
    deterministic cuDNN settings, cuDNN picks a slower algorithm for padding=0 than for 'same'."""
    nd = grad_out.dim() - 2
    same, extra = _same_padding(weight.shape[2:], ntuple(padding, nd), ntuple(dilation, nd))
    g = F.pad(grad_out, [v for e in reversed(extra) for v in (e, e)])
    return _TORCH_INPUT_GRAD[nd]((grad_out.shape[0], weight.shape[1], *in_size), weight, g,
                                 padding=same, dilation=dilation)


def weight_grad_same_torch(x, grad_out, kernel_size, padding=0, dilation=1):
    """The weight gradient as the 'same'-padded problem (see input_grad_same_torch).

    GTX 1070, deterministic cuDNN: 14.1 ms instead of 47.5 ms at 2 x 32 ch, 66^3 reflect-padded."""
    nd = x.dim() - 2
    k = ntuple(kernel_size, nd)
    same, extra = _same_padding(k, ntuple(padding, nd), ntuple(dilation, nd))
    g = F.pad(grad_out, [v for e in reversed(extra) for v in (e, e)])
    return _TORCH_WEIGHT_GRAD[nd](x, (grad_out.shape[1], x.shape[1], *k), g, padding=same, dilation=dilation)


def weight_grad_torch(x, grad_out, kernel_size, padding=0, dilation=1):
    nd = x.dim() - 2
    k = ntuple(kernel_size, nd)
    if nd in _TORCH_WEIGHT_GRAD:
        return _TORCH_WEIGHT_GRAD[nd](x, (grad_out.shape[1], x.shape[1], *k), grad_out,
                                      padding=padding, dilation=dilation)
    p, d = ntuple(padding, nd), ntuple(dilation, nd)
    xp = F.pad(x, (0, 0) * (nd - 1) + (p[0], p[0]))
    T = grad_out.shape[2]
    g = _fold_leading(grad_out, 0, T)
    return torch.stack([torch.nn.grad.conv3d_weight(_fold_leading(xp, i * d[0], T), (grad_out.shape[1], x.shape[1], *k[1:]),
                                                    g, padding=p[1:], dilation=d[1:]) for i in range(k[0])], 2)


# ------------------------------------------------------------------------------------------
# Dispatch: each pass runs whichever eligible implementation is fastest for its shape.
from .dispatch import _FORCED, Op, always  # noqa: E402

_INT32 = 2 ** 31 - 1


def _on_metal(*tensors):
    return (all(t.device.type == "mps" and t.dtype in _metal.DTYPE_NAME and t.dtype == tensors[0].dtype
                for t in tensors) and _metal.tensor_ops())


def _transposed_padding_ok(weight, padding, dilation):
    return all(p <= d * (k - 1) for k, p, d in zip(weight.shape[2:], padding, dilation))


def _fits_int32(c, o, geo):
    return max(geo.x_len * c, geo.positions * o) <= _INT32


def _metal_forward_ok(x, weight, bias, padding, dilation):
    geo = _geometry(x, weight.shape[2:], padding, dilation)
    return _on_metal(x, weight) and _fits_int32(x.shape[1], weight.shape[0], geo)


def _metal_input_grad_ok(grad_out, weight, in_size, padding, dilation):
    return (_on_metal(grad_out, weight) and _transposed_padding_ok(weight, padding, dilation)
            and _fits_int32(weight.shape[0], weight.shape[1], _geometry(in_size, weight.shape[2:], padding, dilation)))


def _flipped_ok(grad_out, weight, in_size, padding, dilation):
    # On CUDA only for 3D kernels up to 3x3x3: cuDNN may run the forward with FFT/Winograd
    # algorithms for larger or 2D kernels (1.3e-3 relative error at 5x5 2D fp32 on the TITAN RTX,
    # where its input-gradient kernel gives 1.6e-7). At 3x3x3 it measured exact (1e-6, RTX 5060 Ti).
    if grad_out.device.type == "cuda" and (grad_out.dim() != 5 or max(weight.shape[2:]) > 3):
        return False
    # With TF32 allowed, cuDNN's forward runs in TF32 (3e-4 error) while its input-gradient kernel
    # stays exact fp32 (2e-7): the flipped form would be less accurate than PyTorch's, so not eligible.
    if grad_out.device.type == "cuda" and grad_out.dtype == torch.float32 and torch.backends.cudnn.allow_tf32:
        return False
    return _transposed_padding_ok(weight, padding, dilation)


def _shifted_ok(*tensors):
    return all(t.dtype == tensors[0].dtype and t.is_floating_point() for t in tensors)


def _metal_weight_grad_ok(x, grad_out, kernel_size, padding, dilation):
    return _on_metal(x, grad_out) and _fits_int32(x.shape[1], grad_out.shape[1],
                                                  _geometry(x, kernel_size, padding, dilation))


def _cudnn_forward(x, weight, bias, padding, dilation):
    from . import cudnn_tuned
    return cudnn_tuned.forward(x, weight, bias, padding, dilation)


def _cudnn_input_grad(grad_out, weight, in_size, padding, dilation):
    from . import cudnn_tuned
    return cudnn_tuned.input_grad(grad_out, weight, in_size, padding, dilation)


def _cudnn_weight_grad(x, grad_out, kernel_size, padding, dilation):
    from . import cudnn_tuned
    return cudnn_tuned.weight_grad(x, grad_out, kernel_size, padding, dilation)


def _cudnn_ok(a, b, *_):
    from . import cudnn_tuned
    return (a.is_cuda and b.device == a.device and a.dtype == b.dtype and 2 <= a.dim() - 2 <= 3
            and cudnn_tuned._mode(a.dtype) is not None and torch.backends.cudnn.enabled and cudnn_tuned.available())


conv_forward = Op("conv_forward", {
    "torch": (forward_torch, always),
    "cudnn": (_cudnn_forward, _cudnn_ok),
    "shifted": (forward_shifted, lambda x, w, *a: _shifted_ok(x, w)),
    "metal": (forward_metal, _metal_forward_ok)})
def _same_ok_dgrad(grad_out, weight, in_size, padding, dilation):
    return grad_out.dim() - 2 <= 3 and _same_ok(weight.shape[2:], padding, dilation)


def _same_ok_wgrad(x, grad_out, kernel_size, padding, dilation):
    return x.dim() - 2 <= 3 and _same_ok(kernel_size, padding, dilation)


conv_input_grad = Op("conv_input_grad", {
    "torch": (input_grad_torch, always),
    "torch_separate": (input_grad_torch, always),   # same kernel; forces the two-call backward
    "cudnn": (_cudnn_input_grad, _cudnn_ok),
    "torch_same": (input_grad_same_torch, _same_ok_dgrad),
    "torch_flipped": (input_grad_flipped_torch, _flipped_ok),
    "shifted": (input_grad_shifted, lambda g, w, size, p, d: _shifted_ok(g, w) and _transposed_padding_ok(w, p, d)),
    "metal": (input_grad_metal, _metal_input_grad_ok)})
def _weight_grad_triton(x, grad_out, kernel_size, padding, dilation):
    from .triton_conv import weight_grad_triton
    return weight_grad_triton(x, grad_out, kernel_size, padding, dilation)


def _weight_grad_triton_rows(x, grad_out, kernel_size, padding, dilation):
    from .triton_conv import weight_grad_triton_rows
    return weight_grad_triton_rows(x, grad_out, kernel_size, padding, dilation)


def _triton_ok(x, grad_out, kernel_size, padding, dilation):
    from .triton_conv import available
    return (available(x) and grad_out.device == x.device and x.dtype == grad_out.dtype
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16))


conv_weight_grad = Op("conv_weight_grad", {
    "torch": (weight_grad_torch, always),
    "torch_same": (weight_grad_same_torch, _same_ok_wgrad),
    "cudnn": (_cudnn_weight_grad, _cudnn_ok),
    "triton": (_weight_grad_triton, _triton_ok),
    "triton_rows": (_weight_grad_triton_rows, _triton_ok),
    "shifted": (weight_grad_shifted, lambda x, g, *a: _shifted_ok(x, g)),
    "metal": (weight_grad_metal, _metal_weight_grad_ok)})


@dataclass(frozen=True)
class ConvSpec:
    """Everything the implementation choice depends on, known when the forward is called."""

    device: str                 # "cuda", "mps" or "cpu"
    arch: tuple                 # CUDA compute capability, or (Apple M generation,)
    dtype: torch.dtype
    batch: int
    c_in: int
    c_out: int
    in_size: tuple
    kernel_size: tuple
    padding: tuple
    dilation: tuple
    cudnn: tuple = ()           # (deterministic, benchmark, allow_tf32, measured plans on) on CUDA: they change the best choice
    cl: bool = False            # channels-last activations and filters (NHWC / NDHWC, KRSC)

    @staticmethod
    def of(x, weight, padding, dilation, dtype=None):
        from . import _platform
        dev = x.device.type
        arch = (_platform.cuda_capability(x.device) if dev == "cuda"
                else (_platform.apple_generation(),) if dev == "mps" else ())
        return ConvSpec(dev, arch, dtype or x.dtype, x.shape[0], x.shape[1], weight.shape[0],
                        tuple(x.shape[2:]), tuple(weight.shape[2:]), tuple(padding), tuple(dilation),
                        _cudnn_flags() if dev == "cuda" else ())

    @property
    def nd(self):
        return len(self.in_size)

    @property
    def geometry(self):
        return Geometry(self.in_size, self.kernel_size, self.padding, self.dilation)

    @property
    def transposed_padding_ok(self):
        return all(p <= d * (k - 1) for k, p, d in zip(self.kernel_size, self.padding, self.dilation))

    @property
    def metal_ready(self):
        geo = self.geometry
        return (self.device == "mps" and _metal.tensor_ops() and self.dtype in _metal.DTYPE_NAME
                and max(geo.x_len * max(self.c_in, self.c_out), geo.positions * max(self.c_in, self.c_out)) <= _INT32)


TORCH_PLAN = ("torch", "torch", "torch")
CUDNN_PLAN = ("cudnn", "cudnn", "cudnn")


@functools.lru_cache(maxsize=4096)
def conv_plan(spec: ConvSpec) -> tuple:
    """(forward, input_grad, weight_grad) implementation names for this convolution.

    On NVIDIA GPUs with cudnn-frontend installed, every pass is measured (ndtorch.cudnn_tuned): the
    fastest deterministic cuDNN plan, or ndtorch's fixed choice from rules.conv_plan if none beats it."""
    from . import cudnn_tuned, rules
    if spec.cl:
        # channels-last: measured cuDNN plans in that order (cudnn-frontend; the Triton kernels read channels-first
        # only), else PyTorch's convolution, which takes channels-last as it is. ndtorch's other kernels would
        # need channels-first copies around every pass.
        if spec.cudnn and cudnn_tuned.eligible(spec) and cudnn_tuned.available():
            return CUDNN_PLAN
        return TORCH_PLAN
    if spec.cudnn and cudnn_tuned.eligible(spec):
        return CUDNN_PLAN
    return rules.conv_plan(spec)


def _run(op_name, impl, *args, cl=False):
    """PyTorch implementations are called directly (traceable); ndtorch's through custom ops."""
    op = {"forward": conv_forward, "input_grad": conv_input_grad, "weight_grad": conv_weight_grad}[op_name]
    if _FORCED and not op.impls[impl][1](*args):
        impl = "torch"   # a forced implementation that does not apply to this layer
    if cl:
        # channels-last: measured cuDNN plans in that order, else PyTorch's pass (which keeps the order)
        if impl == "cudnn" and torch.compiler.is_compiling():
            from . import _ops
            custom = {"forward": _ops.conv_forward, "input_grad": _ops.conv_input_grad,
                      "weight_grad": _ops.conv_weight_grad}[op_name]
            return custom(_ops.CL, *args[:2], *(list(v) if isinstance(v, tuple) else v for v in args[2:]))
        if impl == "cudnn":
            from . import cudnn_tuned
            fn = {"forward": cudnn_tuned.forward, "input_grad": cudnn_tuned.input_grad,
                  "weight_grad": cudnn_tuned.weight_grad}[op_name]
            return fn(*args, cl=True)
        impl = "torch"
        return _cl_out(op.impls[impl][0](*args))
    if impl.startswith("torch"):
        return op.impls[impl][0](*args)
    if not torch.compiler.is_compiling():
        # Eager: call the kernel directly. The custom op's Python dispatch costs about 100 us per pass,
        # which made Omnipose's 2D AMP step on an RTX 4090 (about 100 short passes) 20% slower.
        return op.impls[impl][0](*args).contiguous()
    from . import _ops
    custom = {"forward": _ops.conv_forward, "input_grad": _ops.conv_input_grad, "weight_grad": _ops.conv_weight_grad}[op_name]
    tail = [list(v) if isinstance(v, tuple) else v for v in args[2:]]
    return custom(impl, *args[:2], *tail)


def conv_backward(grad_out, x, weight, padding, dilation, plan, cl, needs):
    """(dx, dweight, dbias) by the planned implementations; `needs` says which of the three are wanted."""
    dx = dw = db = None
    if needs[0]:
        dx = _run("input_grad", plan[1], grad_out, weight, tuple(x.shape[2:]), padding, dilation, cl=cl)
    if needs[1]:
        dw = _run("weight_grad", plan[2], x, grad_out, tuple(weight.shape[2:]), padding, dilation, cl=cl)
    if needs[2]:
        db = grad_out.sum((0, *range(2, grad_out.dim())))
    return dx, dw, db


class _ConvNd(torch.autograd.Function):
    """Used only when the plan includes a ndtorch implementation; otherwise conv_nd calls PyTorch.
    Under torch.compile the ndtorch::conv operator takes its place (_ops.py)."""

    @staticmethod
    def forward(ctx, x, weight, bias, padding, dilation, plan, cl=False):
        ctx.save_for_backward(x, weight)
        ctx.conf = (padding, dilation, bias is not None, plan, cl)
        return _run("forward", plan[0], x, weight, bias, padding, dilation, cl=cl)

    @staticmethod
    def backward(ctx, grad_out):
        if all(name.startswith("torch") for name in ctx.conf[3][1:]):
            return _ConvNd._backward(ctx, grad_out)       # PyTorch's ops: differentiable again (double backward)
        return _ConvNd._backward_once(ctx, grad_out)      # ndtorch kernels: create_graph=True raises clearly

    @staticmethod
    def _backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        padding, dilation, has_bias, plan, cl = ctx.conf
        grad_out = _dense(grad_out, plan, cl)
        needs = (*ctx.needs_input_grad[:2], has_bias and ctx.needs_input_grad[2])
        return (*conv_backward(grad_out, x, weight, padding, dilation, plan, cl, needs), None, None, None, None)

    # ndtorch's kernels record no graph, so a second derivative through them would silently be zero
    _backward_once = staticmethod(torch.autograd.function.once_differentiable(_backward.__func__))


def _apply(x, weight, bias, padding, dilation, plan, cl):
    x, weight = _dense(x, plan, cl), _dense(weight, plan, cl)
    if not torch.compiler.is_compiling():
        return _ConvNd.apply(x, weight, bias, padding, dilation, plan, cl)
    if cl and plan != CUDNN_PLAN:
        return _cl_out(forward_torch(x, weight, bias, padding, dilation))
    from . import _ops
    return _ops.conv(_ops.CL if cl else ",".join(plan), x, weight, bias, list(padding), list(dilation), _ops.CODE)


def _cudnn_flags():
    """The cuDNN settings that change the best plan. Empty when cuDNN is switched off (Omnipose's
    --deterministic does that): every rule was measured against cuDNN, so all passes stay on PyTorch."""
    c = torch.backends.cudnn
    from . import cudnn_tuned
    return (bool(c.deterministic), bool(c.benchmark), bool(c.allow_tf32), cudnn_tuned._ENABLED[0]) if c.enabled else ()


_constant = getattr(torch.compiler, "assume_constant_result", lambda f: f)


_PLANS: dict = {}


@_constant
def _plan_for(*key):
    """The plan from plain values only (device type and index, dtype, input and weight shape,
    padding, dilation, cuDNN flags), so torch.compile evaluates it once at trace time and an eager
    call costs one dictionary lookup."""
    plan = _PLANS.get(key)
    if plan is None:
        from . import _platform
        device_type, device_index, dtype, (batch, c_in, *in_size), (c_out, _, *kernel_size), padding, dilation, cudnn, cl = key
        if device_type == "cuda":
            arch = _platform.cuda_capability(torch.device("cuda", device_index))
        elif device_type == "mps":
            arch = (_platform.apple_generation(),)
        else:
            arch = ()
        if len(_PLANS) >= 4096:
            _PLANS.clear()
        plan = _PLANS[key] = conv_plan(ConvSpec(device_type, arch, dtype, batch, c_in, c_out, tuple(in_size),
                                                tuple(kernel_size), padding, dilation, cudnn, cl))
    return plan


def planned(x, weight):
    """Do this convolution's passes have to be planned? Not when no backward pass will run through
    it: every plan's forward is PyTorch's (rules.conv_plan), so PyTorch's own call is the plan."""
    return bool(_FORCED) or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))


def conv_nd(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Convolution over the trailing 1 to 4 dims of x (B, C, *spatial); zero padding.

    Same arguments as torch.nn.functional.conv{1,2,3}d. The three passes are planned at forward
    time (rules.conv_plan). When all three are PyTorch's, this IS PyTorch's convolution (same
    autograd graph, autocast and double backward); 4D is then a sum of PyTorch 3D convolutions.
    """
    nd = x.dim() - 2
    if not 1 <= nd <= MAX_DIMS:
        raise ValueError(f"{nd} spatial dims; ndtorch supports 1 to {MAX_DIMS}")
    if ntuple(stride, nd) != (1,) * nd or groups != 1:
        if nd > 3:
            raise NotImplementedError("strided or grouped convolution in more than 3 dims")
        return _TORCH_CONV[nd](x, weight, bias, stride, padding, dilation, groups)
    padding, dilation = ntuple(padding, nd), ntuple(dilation, nd)
    if not planned(x, weight):
        if x.is_cuda and nd <= 3:      # the measured cuDNN plan, if one is already known for this shape
            from . import cudnn_tuned
            y = _known_forward(cudnn_tuned, x, weight, bias, padding, dilation)
            if y is not None:
                return y
        return forward_torch(x, weight, bias, padding, dilation)
    device = x.device.type
    autocast = torch.is_autocast_enabled(device)
    dtype = torch.get_autocast_dtype(device) if autocast else x.dtype
    cl = device == "cuda" and channels_last(x, weight)
    plan = _plan_for(device, x.device.index, dtype, tuple(x.shape), tuple(weight.shape), padding, dilation,
                     _cudnn_flags() if device == "cuda" else (), cl)
    if _FORCED:
        plan = tuple(_FORCED.get(op.name, name) for op, name in zip(_PASSES, plan))
    if plan == TORCH_PLAN:
        if cl:      # PyTorch picks the order from the tensors; a one-channel input with a 1x1 filter looks channel-first
            from .cudnn_tuned import to_channels_last
            return _cl_out(forward_torch(to_channels_last(x), to_channels_last(weight), bias, padding, dilation))
        return forward_torch(x, weight, bias, padding, dilation)   # native ops; autocast applies itself
    if autocast:  # our kernels run in the autocast dtype, as PyTorch's convolutions do
        with torch.autocast(device, enabled=False):
            return _apply(x.to(dtype), weight.to(dtype), None if bias is None else bias.to(dtype),
                          padding, dilation, plan, cl)
    return _apply(x, weight, bias, padding, dilation, plan, cl)


def channels_last(x, weight=None) -> bool:
    """Does this convolution run channels-last (NHWC / NDHWC)? Yes when its filter is in that order (its input when
    the filter is the same in both).
    A model is switched by model.to(memory_format=torch.channels_last) (channels_last_3d in 3D) and an input by
    ndtorch.to_channels_last; from there every ndtorch layer keeps the order."""
    from .cudnn_tuned import is_channels_last
    if weight is not None and weight.dim() in (4, 5) and (weight.shape[1] > 1 or math.prod(weight.shape[2:]) > 1):
        return is_channels_last(weight)     # the model's order decides; a stray channels-last input is converted
    return is_channels_last(x)              # a one-channel 1x1 filter is the same in both orders


def _cl_out(y):
    """y with explicit channels-last strides (a one-channel output is dense in both orders)."""
    from .cudnn_tuned import to_channels_last
    return to_channels_last(y)


_PASSES = (conv_forward, conv_input_grad, conv_weight_grad)


def _known_forward(ct, x, weight, bias, padding, dilation):
    """No-gradient forward through a known measured plan, in the autocast dtype if autocast is on."""
    if torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        with torch.autocast("cuda", enabled=False):
            return ct.forward_if_known(x.to(dt), weight.to(dt), None if bias is None else bias.to(dt), padding, dilation)
    return ct.forward_if_known(x, weight, bias, padding, dilation)


def _dense(t, plan, cl=False):
    """t in a dense layout: PyTorch's own kernels take channels-last as it is; ours need channels-first, except
    the measured cuDNN plans of a channels-last convolution."""
    if cl:
        from .cudnn_tuned import to_channels_last
        return to_channels_last(t)
    if all(name.startswith("torch") for name in plan) and t.dim() in (4, 5):
        cl = torch.channels_last if t.dim() == 4 else torch.channels_last_3d
        if t.is_contiguous(memory_format=cl):
            return t
    return t.contiguous()
