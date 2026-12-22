"""Convolution weight gradient for NVIDIA GPUs in Triton, any number of spatial dims (1 to 4).

Same shifted formulation as kernels/shifted_conv.metal: with the input padded and grad_out
embedded at the origin of the same padded grid, kernel tap t reads the input at a fixed flat
offset shift[t], so

    dW[o, c, t] = sum over images and grid positions q of  G[o, q] * X[q + shift[t], c]

Each program computes one (BO x BC) block of dW for one tap over one chunk of positions and
writes fp32 partial sums, which are added afterwards: deterministic, no atomics.

Measured on the TITAN RTX (fp32, quiet GPU): 1.33x over cuDNN's deterministic weight gradient
at 32 ch 64^3, 1.14x at 64 ch 32^3. The packing copies (pack_input, embed) cost about a third
of that kernel's time in a full training step. An implicit-indexing variant without copies was
2-3x slower (per-element index math and strided reads). Not enabled in the rules until verified
end to end on a quiet GPU (see rules.conv_weight_grad).
"""
from __future__ import annotations

import functools
import math

import torch

from .conv import _geometry


@functools.cache
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def wgrad(G, X, SHIFT, OUT, O, C, P, x_len, chunk_len, chunks, c_blocks, taps,
              BO: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, PRECISION: tl.constexpr):
        pid_x, pid_o, pid_z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        t = pid_x // c_blocks
        cb = pid_x % c_blocks
        b = pid_z // chunks
        q0 = (pid_z % chunks) * chunk_len
        q_end = tl.minimum(q0 + chunk_len, P)
        shift = tl.load(SHIFT + t)

        o = pid_o * BO + tl.arange(0, BO)
        c = cb * BC + tl.arange(0, BC)
        k = tl.arange(0, BK)
        g_base = G + b.to(tl.int64) * O * P               # G: (B, O, P), channel-major
        x_base = X + (b.to(tl.int64) * x_len + shift) * C  # X: (B, x_len, C), channels-last
        acc = tl.zeros((BO, BC), dtype=tl.float32)
        for q in range(q0, q_end, BK):
            kk = q + k
            g = tl.load(g_base + o[:, None] * P + kk[None, :],
                        mask=(o[:, None] < O) & (kk[None, :] < q_end), other=0.0)
            x = tl.load(x_base + kk[:, None] * C + c[None, :],
                        mask=(kk[:, None] < q_end) & (c[None, :] < C), other=0.0)
            acc = tl.dot(g, x, acc, input_precision=PRECISION)
        out = OUT + pid_z.to(tl.int64) * O * C * taps
        tl.store(out + (o[:, None] * C + c[None, :]) * taps + t, acc,
                 mask=(o[:, None] < O) & (c[None, :] < C))

    return wgrad


@functools.cache
def _sm_count(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _tiles(O, C):
    """(BO, BC, BK, warps, stages), chosen offline on the TITAN RTX."""
    return (32, 32, 128, 4, 4) if max(O, C) <= 32 else (64, 64, 32, 4, 4)


def weight_grad_triton(x, grad_out, kernel_size, padding=0, dilation=1, config=None):
    geo = _geometry(x, kernel_size, padding, dilation)
    B, C, O = x.shape[0], x.shape[1], grad_out.shape[1]
    X = geo.pack_input(x)                          # (B, x_len, C)
    G = geo.embed(grad_out)                        # (B, O, P)
    P, taps = geo.positions, len(geo.shifts)
    BO, BC, BK, warps, stages = config or _tiles(O, C)
    c_blocks, o_blocks = math.ceil(C / BC), math.ceil(O / BO)
    chunks = max(1, min(math.ceil(4 * _sm_count(x.device) / (taps * c_blocks * o_blocks * B)), P // (BK * 16)))
    chunk_len = math.ceil(math.ceil(P / chunks) / BK) * BK
    chunks = math.ceil(P / chunk_len)
    partial = torch.empty(B * chunks, O, C, taps, device=x.device, dtype=torch.float32)
    ieee = x.dtype != torch.float32 or not torch.backends.cuda.matmul.allow_tf32
    _kernel()[(taps * c_blocks, o_blocks, B * chunks)](
        G, X, geo.shift_table(x.device), partial, O, C, P, geo.x_len, chunk_len, chunks, c_blocks, taps,
        BO=BO, BC=BC, BK=BK, PRECISION="ieee" if ieee else "tf32", num_warps=warps, num_stages=stages)
    dw = partial.sum(0) if partial.shape[0] > 1 else partial[0]
    return dw.to(x.dtype).reshape(O, C, *geo.kernel_size)


def available(x) -> bool:
    if x.device.type != "cuda":
        return False
    try:
        import triton  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------------------------------
# Row-wise variant: no packed copies. Output positions are walked row by row (innermost dim);
# within a row they are contiguous in grad_out and, for a given tap, in the input too, so each
# row needs one scalar index computation and each tile is two contiguous loads.
@functools.cache
def _row_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def wgrad_rows(G, X, TAP, OUT, O, C, rows, W, IN_NUMEL, Wi,
                   S1, S2, I0, I1, I2,                 # output row counts (dims 1-2), input sizes (dims 0-2), 4-D padded
                   row_chunk, chunks, c_blocks,
                   taps, BO: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, PRECISION: tl.constexpr):
        pid_x, pid_o, pid_z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        t = pid_x // c_blocks
        cb = pid_x % c_blocks
        b = pid_z // chunks
        r0 = (pid_z % chunks) * row_chunk
        r1 = tl.minimum(r0 + row_chunk, rows)
        a0 = tl.load(TAP + t * 4)
        a1 = tl.load(TAP + t * 4 + 1)
        a2 = tl.load(TAP + t * 4 + 2)
        a3 = tl.load(TAP + t * 4 + 3)
        o = pid_o * BO + tl.arange(0, BO)
        c = cb * BC + tl.arange(0, BC)
        k = tl.arange(0, BK)
        Q = rows * W
        g_base = G + b.to(tl.int64) * O * Q
        x_base = X + b.to(tl.int64) * C * IN_NUMEL
        acc = tl.zeros((BO, BC), dtype=tl.float32)
        for r in range(r0, r1):
            u2 = r % S2                      # output row -> outer coordinates (scalar, once per row)
            u1 = (r // S2) % S1
            u0 = r // (S2 * S1)
            v0, v1, v2 = u0 + a0, u1 + a1, u2 + a2
            row_ok = (v0 >= 0) & (v0 < I0) & (v1 >= 0) & (v1 < I1) & (v2 >= 0) & (v2 < I2)
            if row_ok:
                in_row = ((v0 * I1 + v1) * I2 + v2) * Wi + a3
                for w0 in range(0, W, BK):
                    w = w0 + k
                    wi = w + a3
                    g = tl.load(g_base + o[:, None] * Q + r * W + w[None, :],
                                mask=(o[:, None] < O) & (w[None, :] < W), other=0.0)
                    x = tl.load(x_base + c[:, None].to(tl.int64) * IN_NUMEL + in_row + w[None, :],
                                mask=(c[:, None] < C) & (w[None, :] < W) & (wi[None, :] >= 0) & (wi[None, :] < Wi), other=0.0)
                    acc = tl.dot(g, tl.trans(x), acc, input_precision=PRECISION)
        out = OUT + pid_z.to(tl.int64) * O * C * taps
        tl.store(out + (o[:, None] * C + c[None, :]) * taps + t, acc, mask=(o[:, None] < O) & (c[None, :] < C))

    return wgrad_rows


@functools.lru_cache(maxsize=256)
def _tap_offsets(kernel_size, padding, dilation, device):
    """(taps, 4) int32 per-dimension input offsets (tap * dilation - padding), leading dims 0."""
    import itertools
    rows = []
    for tap in itertools.product(*(range(k) for k in kernel_size)):
        off = [t * d - p for t, d, p in zip(tap, dilation, padding)]
        rows.append([0] * (4 - len(off)) + off)
    return torch.tensor(rows, dtype=torch.int32, device=device)


def weight_grad_triton_rows(x, grad_out, kernel_size, padding=0, dilation=1, config=None):
    from .conv import ntuple
    nd = x.dim() - 2
    k, p, d = ntuple(kernel_size, nd), ntuple(padding, nd), ntuple(dilation, nd)
    x, grad_out = x.contiguous(), grad_out.contiguous()
    B, C, O = x.shape[0], x.shape[1], grad_out.shape[1]
    out4 = [1] * (4 - nd) + list(grad_out.shape[2:])
    in4 = [1] * (4 - nd) + list(x.shape[2:])
    W, Wi = out4[3], in4[3]
    rows = out4[0] * out4[1] * out4[2]
    taps = math.prod(k)
    BO, BC = (32, 32) if max(O, C) <= 32 else (64, 64)
    BK = config[2] if config else (64 if W >= 64 else 32 if W >= 32 else 16)
    warps, stages = (config[3], config[4]) if config else (4, 3)
    c_blocks, o_blocks = math.ceil(C / BC), math.ceil(O / BO)
    chunks = max(1, min(math.ceil(4 * _sm_count(x.device) / (taps * c_blocks * o_blocks * B)), rows))
    row_chunk = math.ceil(rows / chunks)
    chunks = math.ceil(rows / row_chunk)
    partial = torch.empty(B * chunks, O, C, taps, device=x.device, dtype=torch.float32)
    ieee = x.dtype != torch.float32 or not torch.backends.cuda.matmul.allow_tf32
    _row_kernel()[(taps * c_blocks, o_blocks, B * chunks)](
        grad_out, x, _tap_offsets(k, p, d, x.device), partial, O, C, rows, W, math.prod(in4), Wi,
        out4[1], out4[2], in4[0], in4[1], in4[2], row_chunk, chunks, c_blocks, taps,
        BO=BO, BC=BC, BK=BK, PRECISION="ieee" if ieee else "tf32", num_warps=warps, num_stages=stages)
    dw = partial.sum(0) if partial.shape[0] > 1 else partial[0]
    return dw.to(x.dtype).reshape(O, C, *k)
