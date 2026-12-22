"""Channels-last reflect / replicate / circular padding on NVIDIA GPUs, one Triton kernel per direction.

layers._pad_forward_cl (an index_select of channel rows) and layers._pad_adjoint_cl (a clone of the core, a
border gather, and one ordered index_add_ per round of _border_rounds) issue several small launches each, which
is most of their cost on a host with a slow CPU. These kernels do the same work in one launch each, on the same
(B, *spatial, C) view of a channels-last tensor (2D runs as 3D with a leading axis of length 1):

* forward: y[b, j, c] = x[b, src(j), c] with src the per-axis source index of _pad_index.
* adjoint: each output element starts from the core term g[b, i + before, c] and then adds every border copy
  of i in ascending padded flat index, the order the index_add_ rounds use, rounding to the tensor's dtype
  after every add (fp16 / bf16 sums are formed in fp32 and rounded; fp32 has more than 2p + 2 bits for
  either, so each step is the correctly rounded sum, as with index_add_). No atomics: deterministic, and
  bit-identical to _pad_adjoint_cl and to the channels-first _pad_adjoint.

The border copies of an element are the Cartesian product of per-axis lists (the padded positions copying
source i along that axis, ascending), so lexicographic loops over them visit the flat padded indices in
ascending order.
"""
from __future__ import annotations

import functools
import math
import os

import torch

# NDTORCH_TRITON_PAD=0 keeps the torch implementations (for A/B timing)
_ENABLED = os.environ.get("NDTORCH_TRITON_PAD", "1") != "0"
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_MODES = ("reflect", "replicate", "circular")
ELEMENTS = 2048          # elements per program


@functools.cache
def _has_triton():
    try:
        import triton  # noqa: F401
        return True
    except ImportError:
        return False


@functools.cache
def _kernels():
    import triton
    import triton.language as tl

    # Each program takes BQ positions x BC channels: the index arithmetic and table lookups are done once per
    # position and shared by its channels, whose loads and stores are contiguous. Sizes are not specialized on
    # (Triton would compile a variant per divisibility class of every size), so a network compiles one variant
    # per (dtype, channel block, table widths) instead of one per layer shape.
    @triton.jit(do_not_specialize=["Q", "S0", "S1", "S2", "P0", "P1", "P2"])
    def forward(X, Y, T0, T1, T2, Q, C, S0, S1, S2, P0, P1, P2, BQ: tl.constexpr, BC: tl.constexpr):
        q = tl.program_id(0) * BQ + tl.arange(0, BQ)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        qm = q < Q
        j2 = q % P2
        r = q // P2
        j1 = r % P1
        r = r // P1
        j0 = r % P0
        b = r // P0
        i0 = tl.load(T0 + j0, mask=qm, other=0)
        i1 = tl.load(T1 + j1, mask=qm, other=0)
        i2 = tl.load(T2 + j2, mask=qm, other=0)
        src = ((b * S0 + i0) * S1 + i1) * S2 + i2
        m = qm[:, None] & (c < C)[None, :]
        v = tl.load(X + src[:, None] * C + c[None, :], mask=m)
        tl.store(Y + q[:, None] * C + c[None, :], v, mask=m)

    @triton.jit(do_not_specialize=["Q", "S0", "S1", "S2", "P0", "P1", "P2", "B0", "B1", "B2"])
    def adjoint(G, Y, A0, A1, A2, Q, C, S0, S1, S2, P0, P1, P2, B0, B1, B2,
                K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, HALF: tl.constexpr,
                BQ: tl.constexpr, BC: tl.constexpr):
        q = tl.program_id(0) * BQ + tl.arange(0, BQ)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        qm = q < Q
        i2 = q % S2
        r = q // S2
        i1 = r % S1
        r = r // S1
        i0 = r % S0
        b = r // S0
        c0, c1, c2 = i0 + B0, i1 + B1, i2 + B2                    # the core position in the padded grid
        cm = (c < C)[None, :]
        acc = tl.load(G + ((((b * P0 + c0) * P1 + c1) * P2 + c2) * C)[:, None] + c[None, :],
                      mask=qm[:, None] & cm, other=0)
        for k0 in tl.static_range(K0):
            j0 = tl.load(A0 + i0 * K0 + k0, mask=qm, other=-1)
            for k1 in tl.static_range(K1):
                j1 = tl.load(A1 + i1 * K1 + k1, mask=qm, other=-1)
                for k2 in tl.static_range(K2):
                    j2 = tl.load(A2 + i2 * K2 + k2, mask=qm, other=-1)
                    ok = (j0 >= 0) & (j1 >= 0) & (j2 >= 0) & ((j0 != c0) | (j1 != c1) | (j2 != c2))
                    okc = ok[:, None] & cm
                    v = tl.load(G + ((((b * P0 + j0) * P1 + j1) * P2 + j2) * C)[:, None] + c[None, :],
                                mask=okc, other=0)
                    if HALF:
                        s = (acc.to(tl.float32) + v.to(tl.float32)).to(acc.dtype, fp_downcast_rounding="rtne")
                    else:
                        s = acc + v
                    acc = tl.where(okc, s, acc)
        tl.store(Y + q[:, None] * C + c[None, :], acc, mask=qm[:, None] & cm)

    return forward, adjoint


@functools.lru_cache(maxsize=256)
def _axis_tables(n, before, after, mode, device):
    """Per-axis tables: source index of every padded position (forward), and for every source index the
    padded positions that copy it, ascending, padded with -1 to the longest list (adjoint)."""
    from .layers import _pad_index
    src = _pad_index(n, before, after, mode, "cpu")
    order = torch.sort(src, stable=True)
    counts = torch.bincount(src, minlength=n)
    K = int(counts.max())
    rank = torch.arange(len(src)) - (counts.cumsum(0) - counts).repeat_interleave(counts)
    adj = torch.full((n, K), -1, dtype=torch.int32)
    adj[order.values, rank] = order.indices.to(torch.int32)     # stable sort: positions ascending per source
    return src.to(torch.int32).to(device), adj.flatten().to(device), K


def _fmt(t):
    return torch.channels_last if t.dim() == 4 else torch.channels_last_3d


def applies(t, pads, mode):
    """Run the Triton kernels? CUDA, 2 or 3 spatial dims, a supported mode and dtype, int32 offsets (padded size
    included), eager."""
    if not (_ENABLED and t.is_cuda and t.dim() in (4, 5) and mode in _MODES and t.dtype in _DTYPES and _has_triton()):
        return False
    if t.numel() >= 2 ** 30:                 # int32 offsets: check the padded size exactly only for huge tensors
        out = t.shape[0] * t.shape[1] * math.prod(n + b + a for n, (b, a) in zip(t.shape[2:], pads))
        if max(out, t.numel()) >= 2 ** 31:
            return False
    return not torch.compiler.is_compiling()


def _geometry(size, pads):
    size, pads = tuple(size), tuple(pads)
    if len(size) == 2:
        size, pads = (1,) + size, ((0, 0),) + pads
    return size, pads


# A layer pads the same shape every step, so each (direction, shape, dtype, pads, mode, device) gets a plan: the
# output geometry, the tables, the argument list, and after the first launch the compiled kernel, which is then
# launched directly (Triton's JIT dispatch binds and specializes every argument on every call: ~7 us of CPU).
_PLANS = {}


class _Plan:
    __slots__ = ("out_shape", "fmt", "grid", "args", "meta", "kernel", "compiled", "device")


def _plan(adjoint, t, pads, mode):
    key = (adjoint, tuple(t.shape), t.dtype, pads, mode, t.device)
    p = _PLANS.get(key)
    if p is not None:
        return p
    p = _Plan()
    B, C, *outer = t.shape
    size = [n - b - a for n, (b, a) in zip(outer, pads)] if adjoint else list(outer)
    padded = [n + b + a for n, (b, a) in zip(size, pads)]
    p.out_shape = (B, C, *(size if adjoint else padded))
    p.fmt, p.device = _fmt(t), t.device
    S, P = _geometry(size, pads)
    tabs = [_axis_tables(n, b, a, mode, t.device) for n, (b, a) in zip(S, P)]
    Pp = [n + b + a for n, (b, a) in zip(S, P)]
    Q = B * (math.prod(size) if adjoint else math.prod(padded))          # positions
    BC = min(triton_next_pow2(C), 128)
    BQ = max(8, ELEMENTS // BC)
    p.grid = (triton_cdiv(Q, BQ), triton_cdiv(C, BC), 1)
    p.kernel = _kernels()[1 if adjoint else 0]
    if adjoint:
        p.args = (*(x[1] for x in tabs), Q, C, *S, *Pp, *(b for b, _ in P))
        p.meta = dict(K0=tabs[0][2], K1=tabs[1][2], K2=tabs[2][2], HALF=t.element_size() == 2, BQ=BQ, BC=BC)
    else:
        p.args = (*(x[0] for x in tabs), Q, C, *S, *Pp)
        p.meta = dict(BQ=BQ, BC=BC)
    p.compiled = None
    if len(_PLANS) >= 1024:          # many shapes (inference over varied images): start over rather than grow
        _PLANS.clear()
    _PLANS[key] = p
    return p


def _run(p, src):
    """Launch plan p on src; returns the (channels-last) output."""
    y = torch.empty(p.out_shape, dtype=src.dtype, device=src.device, memory_format=p.fmt)
    if y.numel() == 0:
        return y
    idx = p.device.index if p.device.index is not None else torch.cuda.current_device()
    c = p.compiled
    if c is not None and _fast_launch_supported():
        from triton import knobs
        if _idle(knobs.runtime.launch_enter_hook) and _idle(knobs.runtime.launch_exit_hook):
            # (a registered launch hook, e.g. a profiler's, gets Triton's own launch path below)
            # Triton launches on the current stream of the current device: the same here, on src's device
            c.run(*p.grid, torch._C._cuda_getCurrentRawStream(idx), c.function, c.packed_metadata, None, None, None,
                  src, y, *p.args, *p.meta.values())
            return y
    if idx != torch.cuda.current_device():
        with torch.cuda.device(idx):
            p.compiled = p.kernel[p.grid](src, y, *p.args, **p.meta, num_warps=4)
    else:
        p.compiled = p.kernel[p.grid](src, y, *p.args, **p.meta, num_warps=4)
    return y


def _idle(hook):
    """No launch hook: None, or (Triton 3.4+) an empty HookChain."""
    return hook is None or getattr(hook, "calls", None) == []


@functools.cache
def _fast_launch_supported():
    import triton
    return int(triton.__version__.split(".")[0]) == 3


def pad_forward(x, pads, mode):
    """_pad_forward_cl for a CUDA tensor: x (B, C, *spatial), output channels-last."""
    if not x.is_contiguous(memory_format=_fmt(x)):
        x = x.contiguous(memory_format=_fmt(x))
    return _run(_plan(False, x, pads, mode), x)


def pad_adjoint(g, pads, mode):
    """_pad_adjoint_cl for a CUDA tensor: g (B, C, *padded), output channels-last."""
    if not g.is_contiguous(memory_format=_fmt(g)):
        g = g.contiguous(memory_format=_fmt(g))
    return _run(_plan(True, g, pads, mode), g)


def triton_next_pow2(n):
    return 1 << max(0, int(n) - 1).bit_length()


def triton_cdiv(a, b):
    return -(-a // b)
