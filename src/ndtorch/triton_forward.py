"""Exact fp32 convolution forward for NVIDIA GPUs in Triton, 1 to 3 spatial dims, stride 1.

cuDNN has no fast deterministic fp32 forward once TF32 is off: its plans run 3D convolutions at a
few percent of the card's fp32 peak. This kernel is an implicit matrix product on the unpadded
(B, C, *spatial) layout, with no packing copies:

    y[b, o, q] = sum over k of  W[o, k] * x[b, koff[k] + base[q]]

with k = c * taps + tap (so W is the weight reshaped to (O, C * taps), no copy), koff[k] =
c * in_numel + shift[tap] from a small table, and base[q] the flat input offset of output
position q. Every program sums k in the same fixed order with fused multiply-adds in fp32
(input_precision="ieee", no tensor cores): deterministic and bit-repeatable, no atomics.

Zero padding is a mask in the kernel (PAD), so the input gradient, a forward of grad_out with
the flipped, transposed kernel and padding (k - 1) * d - p, runs on the same code.
"""
from __future__ import annotations

import functools
import itertools
import math

import torch

MAX_ND = 3
DEFAULT_CONFIG = (64, 128, 16, 8, 3)     # (BO, BQ, BK, warps, stages)


@functools.cache
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def forward(X, W, KOFF, KD, Y, BIAS, O, K, Q, X_BATCH,
                Ho, Wo, Di, Hi, Wi,
                BO: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
                PAD: tl.constexpr, HAS_BIAS: tl.constexpr, EVEN_K: tl.constexpr, PRECISION: tl.constexpr):
        pid_q, pid_o, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        q = pid_q * BQ + tl.arange(0, BQ)
        o = pid_o * BO + tl.arange(0, BO)
        q_ok = q < Q
        o_ok = o < O
        w = q % Wo
        h = (q // Wo) % Ho
        d = q // (Wo * Ho)
        base = tl.where(q_ok, (d * Hi + h) * Wi + w, 0)
        x_base = X + b.to(tl.int64) * X_BATCH
        w_row = W + o[:, None].to(tl.int64) * K
        acc = tl.zeros((BO, BQ), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            k_ok = kk < K
            if EVEN_K:
                koff = tl.load(KOFF + kk)
                wt = tl.load(w_row + kk[None, :], mask=o_ok[:, None], other=0.0)
                m = q_ok[None, :]
            else:
                koff = tl.load(KOFF + kk, mask=k_ok, other=0)
                wt = tl.load(w_row + kk[None, :], mask=o_ok[:, None] & k_ok[None, :], other=0.0)
                m = q_ok[None, :] & k_ok[:, None]
            if PAD:
                # per-k offset of the tap along each dim (tap * dilation - padding), packed (K, 3)
                ka = tl.load(KD + kk * 3, mask=k_ok, other=0)
                kb = tl.load(KD + kk * 3 + 1, mask=k_ok, other=0)
                kc = tl.load(KD + kk * 3 + 2, mask=k_ok, other=0)
                dd = d[None, :] + ka[:, None]
                hh = h[None, :] + kb[:, None]
                ww = w[None, :] + kc[:, None]
                m = m & (dd >= 0) & (dd < Di) & (hh >= 0) & (hh < Hi) & (ww >= 0) & (ww < Wi)
            x = tl.load(x_base + koff[:, None] + base[None, :], mask=m, other=0.0)
            acc = tl.dot(wt, x, acc, input_precision=PRECISION)
        if HAS_BIAS:
            acc += tl.load(BIAS + o, mask=o_ok, other=0.0)[:, None]
        y = Y + b.to(tl.int64) * O * Q
        # int64: O * Q (one sample's output) can pass 2**31 even when every input offset fits int32
        tl.store(y + o[:, None].to(tl.int64) * Q + q[None, :], acc, mask=o_ok[:, None] & q_ok[None, :])

    return forward


def _pad3(t, fill):
    return (fill,) * (MAX_ND - len(t)) + tuple(t)


@functools.lru_cache(maxsize=512)
def _tables(c_in, in_size, kernel_size, padding, dilation, device):
    """koff (K,) int32 and per-dim tap offsets (K, 3) int32, k = c * taps + tap."""
    nd = len(in_size)
    strides = [math.prod(in_size[i + 1:]) for i in range(nd)]
    in_numel = math.prod(in_size)
    taps = list(itertools.product(*(range(k) for k in kernel_size)))
    offs = [[t * d - p for t, d, p in zip(tap, dilation, padding)] for tap in taps]
    shift = [sum(o * s for o, s in zip(off, strides)) for off in offs]
    koff = [c * in_numel + s for c in range(c_in) for s in shift]
    kd = [_pad3(off, 0) for _ in range(c_in) for off in offs]
    return (torch.tensor(koff, dtype=torch.int32, device=device),
            torch.tensor(kd, dtype=torch.int32, device=device))


def offsets_fit(c_in, in_size, out_size) -> bool:
    """Do the kernel's int32 offsets fit: input offsets (c * in_numel + base) and output positions q?
    The output store itself is int64."""
    return c_in * math.prod(in_size) + math.prod(in_size) < 2 ** 31 and math.prod(out_size) < 2 ** 31


def supports(x, weight, padding=0, dilation=1) -> bool:
    nd = x.dim() - 2
    if not (x.is_cuda and 1 <= nd <= MAX_ND and x.dtype == torch.float32 and weight.dtype == torch.float32):
        return False
    from .conv import ntuple
    p, d = ntuple(padding, nd), ntuple(dilation, nd)
    out_size = tuple(s + 2 * pp - (kk - 1) * dd for s, pp, kk, dd in zip(x.shape[2:], p, weight.shape[2:], d))
    return offsets_fit(x.shape[1], tuple(x.shape[2:]), out_size) and _has_triton()


@functools.cache
def _has_triton():
    try:
        import triton  # noqa: F401
        return True
    except ImportError:
        return False


def forward(x, weight, bias=None, padding=0, dilation=1, config=None, precision="ieee"):
    """conv{1,2,3}d(x, weight, bias, stride=1, padding, dilation), groups 1, fp32. precision "ieee" is exact
    fp32 (fused multiply-adds, no tensor cores); "tf32" runs the products on tensor cores."""
    from .conv import ntuple
    nd = x.dim() - 2
    p, d = ntuple(padding, nd), ntuple(dilation, nd)
    k = tuple(weight.shape[2:])
    x = x.contiguous()
    B, C, O = x.shape[0], x.shape[1], weight.shape[0]
    in_size = tuple(x.shape[2:])
    out_size = tuple(s + 2 * pp - (kk - 1) * dd for s, pp, kk, dd in zip(in_size, p, k, d))
    K, Q = C * math.prod(k), math.prod(out_size)
    W = weight.reshape(O, K).contiguous()
    koff, kd = _tables(C, in_size, k, p, d, str(x.device))
    y = torch.empty(B, O, *out_size, device=x.device, dtype=torch.float32)
    BO, BQ, BK, warps, stages = config or DEFAULT_CONFIG
    i3, o3 = _pad3(in_size, 1), _pad3(out_size, 1)
    # Triton launches on the current device and stream: make that x's device, not whichever is current.
    with torch.cuda.device(x.device):
        _kernel()[(math.ceil(Q / BQ), math.ceil(O / BO), B)](
            x, W, koff, kd, y, bias.contiguous() if bias is not None else W, O, K, Q, C * math.prod(in_size),
            o3[1], o3[2], i3[0], i3[1], i3[2],
            BO=BO, BQ=BQ, BK=BK, PAD=any(p), HAS_BIAS=bias is not None, EVEN_K=K % BK == 0, PRECISION=precision,
            num_warps=warps, num_stages=stages, enable_fp_fusion=True)
    return y


def input_grad(grad_out, weight, in_size, padding=0, dilation=1, config=None, precision="ieee"):
    """The forward of grad_out with the flipped, transposed kernel."""
    from .conv import ntuple
    nd = grad_out.dim() - 2
    k, p, d = weight.shape[2:], ntuple(padding, nd), ntuple(dilation, nd)
    pad_t = tuple(dd * (kk - 1) - pp for kk, pp, dd in zip(k, p, d))
    if min(pad_t) < 0:
        raise ValueError("padding larger than the kernel reach")
    w_t = weight.transpose(0, 1).flip(tuple(range(2, 2 + nd)))
    return forward(grad_out, w_t, None, pad_t, d, config, precision)


# Tile configs (BO, BQ, BK, warps, stages) the tuner times for each problem: the winners of a full sweep
# over Omnipose's 3D U-Net on the RTX 5060 Ti and TITAN RTX.
_CANDIDATES = (
    (16, 128, 32, 4, 3), (16, 256, 32, 4, 3),
    (32, 128, 16, 4, 2), (32, 128, 32, 4, 3), (32, 256, 16, 4, 3), (32, 256, 32, 4, 3),
    (64, 64, 32, 4, 3), (64, 128, 16, 4, 2), (64, 128, 32, 4, 3),
    (128, 64, 16, 4, 2), (128, 64, 32, 4, 3),
)


def candidates(o):
    """Configs for o output channels: no tile wider than needed, and BO 16 only for o <= 16."""
    cap = max(32, 1 << (o - 1).bit_length())
    return [c for c in _CANDIDATES if c[0] <= cap and (c[0] > 16 or o <= 16)]
