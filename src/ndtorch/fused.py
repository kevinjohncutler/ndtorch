"""Batch norm, ReLU, and the reflect padding of a convolution as one operation, for training without torch.compile.

U-Nets often repeat ``nn.Sequential(BatchNorm, ReLU, Conv(padding_mode="reflect"))``. As separate layers that
writes the activations three times forward and the gradients three times backward. Here the forward reads the
activations once for the batch statistics and writes the normalized, rectified, padded result directly. The
backward folds the padding back and applies the ReLU in one pass, then finishes batch norm.

The kernels are Triton on NVIDIA GPUs (below) and Metal on Apple GPUs (kernels/norm_relu_pad.metal). The
statistics come from PyTorch's synchronized-batch-norm kernels on CUDA and from ndtorch's batch norm on a Mac.
"""
from __future__ import annotations

import functools

import torch
import torch.nn as nn

from . import _metal, _platform
from .conv import conv_nd
from .layers import _batch_norm_metal_backward, _batch_norm_metal_stats


@functools.cache
def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def place(i, B, C, Z, Y, X, CL: tl.constexpr):
        """Element i, in memory order, as (b, c, z, y, x)."""
        tl.static_assert(CL >= 0)          # Triton finds the annotations' tl only if the body uses it
        if CL:
            c = i % C
            t = i // C
            x = t % X
            t = t // X
            y = t % Y
            t = t // Y
            z = t % Z
            b = t // Z
        else:
            x = i % X
            t = i // X
            y = t % Y
            t = t // Y
            z = t % Z
            t = t // Z
            c = t % C
            b = t // C
        return b, c, z, y, x

    @triton.jit
    def at(b, c, z, y, x, C, Z, Y, X, CL: tl.constexpr):
        tl.static_assert(CL >= 0)
        if CL:
            r = (((b * Z + z) * Y + y) * X + x) * C + c
        else:
            r = (((b * C + c) * Z + z) * Y + y) * X + x
        return r

    @triton.jit
    def mirror(p, n):
        p = tl.where(p < 0, -p, p)
        return tl.where(p >= n, 2 * (n - 1) - p, p)

    @triton.jit
    def norm_relu_pad(IN, SCALE, SHIFT, OUT, B, C, Z, Y, X, PZ, PY, PX, N, CL: tl.constexpr, BLOCK: tl.constexpr):
        """OUT = pad(relu(IN * scale + shift))."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        b, c, z, y, x = place(i, B, C, Z + 2 * PZ, Y + 2 * PY, X + 2 * PX, CL)
        s = at(b, c, mirror(z - PZ, Z), mirror(y - PY, Y), mirror(x - PX, X), C, Z, Y, X, CL)
        v = tl.load(IN + s, mask=m, other=0.0).to(tl.float32)
        v = v * tl.load(SCALE + c, mask=m, other=0.0) + tl.load(SHIFT + c, mask=m, other=0.0)
        tl.store(OUT + i, tl.maximum(v, 0.0), mask=m)

    @triton.jit
    def twin(p, n, P, SIDE: tl.constexpr):
        """Where padding copied index p: itself (0), the lower (1), or the upper (2) border. (padded index, valid)"""
        tl.static_assert(SIDE >= 0)
        if SIDE == 0:
            q = p + P
            ok = p >= 0
        elif SIDE == 1:
            q = P - p
            ok = (p >= 1) & (p <= P)
        else:
            q = 2 * (n - 1) - p + P
            ok = (p <= n - 2) & (p >= n - 1 - P)
        return q, ok

    @triton.jit
    def fold_relu(G, IN, SCALE, SHIFT, OUT, B, C, Z, Y, X, PZ, PY, PX, N, CL: tl.constexpr, ND: tl.constexpr,
                  BLOCK: tl.constexpr):
        """The adjoint of the padding, times the ReLU mask: the gradient with respect to the normalized values."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        b, c, z, y, x = place(i, B, C, Z, Y, X, CL)
        v = tl.load(IN + i, mask=m, other=0.0).to(tl.float32)
        v = v * tl.load(SCALE + c, mask=m, other=0.0) + tl.load(SHIFT + c, mask=m, other=0.0)
        m = m & (v > 0.0)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        NZ: tl.constexpr = 1 + 2 * (ND - 2)
        for a in tl.static_range(NZ):
            qz, oz = twin(z, Z, PZ, a)
            for d in tl.static_range(3):
                qy, oy = twin(y, Y, PY, d)
                for e in tl.static_range(3):
                    qx, ox = twin(x, X, PX, e)
                    s = at(b, c, qz, qy, qx, C, Z + 2 * PZ, Y + 2 * PY, X + 2 * PX, CL)
                    acc += tl.load(G + s, mask=m & oz & oy & ox, other=0.0).to(tl.float32)
        tl.store(OUT + i, acc, mask=i < N)

    return norm_relu_pad, fold_relu


def _launch(name, shape, cl, nd, *tensors):
    """Run a kernel over its last tensor. shape: (B, C, Z, Y, X, padding of Z, Y, X)."""
    out = tensors[-1]
    if out.is_mps:
        rows = shape[0] * shape[1]
        kernel = getattr(_metal.library("norm_relu_pad"), f"{name}_{_metal.DTYPE_NAME[out.dtype]}")
        kernel(*tensors, list(shape[1:]), arg_casts={len(tensors): "int32"}, threads=(out.numel() // rows, rows))
        _metal.commit()
        return
    kernel, block = _kernels()[name == "fold_relu"], 1024
    const = dict(ND=nd) if name == "fold_relu" else {}
    with torch.cuda.device(out.device):         # Triton launches on the current device
        kernel[((out.numel() + block - 1) // block,)](*tensors, *shape, out.numel(), CL=cl, BLOCK=block, **const)


def _stats(x, weight, bias, eps):
    """(4, C) fp32: mean, variance (Mac) or inverse standard deviation (CUDA), scale, and shift."""
    if x.is_mps:
        return _batch_norm_metal_stats(x, weight, bias, eps)
    mean, invstd = torch.batch_norm_stats(x, eps)
    scale = weight * invstd
    return torch.stack([mean, invstd, scale, bias - mean * scale])


def _norm_backward(g, x, stats, weight, eps):
    """Batch norm's backward: gradients of the input, the weight, and the bias."""
    if x.is_mps:
        return _batch_norm_metal_backward(g, x, stats, eps)
    mean, invstd = stats[0], stats[1]
    dy, dy_x, dw, db = torch.batch_norm_backward_reduce(g, x, mean, invstd, weight, True, True, True)
    count = torch.full((1,), x.numel() // x.shape[1], dtype=torch.int32, device=x.device)
    return torch.batch_norm_backward_elemt(g, x, mean, invstd, weight, dy, dy_x, count), dw, db


class _NormReluPad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps, pads):
        nd = x.dim() - 2
        last = torch.channels_last if nd == 2 else torch.channels_last_3d
        # channels-last is kept on CUDA; the Metal kernels read channels-first
        cl = x.is_cuda and x.is_contiguous(memory_format=last) and not x.is_contiguous()
        order = last if cl else torch.contiguous_format
        x = x.contiguous(memory_format=order)
        w, b = weight.float(), bias.float()
        stats = _stats(x, w, b, eps)
        out = torch.empty((*x.shape[:2], *(n + 2 * p for n, p in zip(x.shape[2:], pads))), dtype=x.dtype, device=x.device,
                          memory_format=order)
        flat = (1,) * (3 - nd), (0,) * (3 - nd)             # 2D runs as 3D with one plane
        shape = (*x.shape[:2], *flat[0], *x.shape[2:], *flat[1], *pads)
        _launch("norm_relu_pad", shape, cl, nd, x, stats[2], stats[3], out)
        ctx.save_for_backward(x, w, stats)
        ctx.conf = eps, shape, cl, nd, order
        return out, stats[0].clone(), stats[1].clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out, _mean, _spread):
        x, w, stats = ctx.saved_tensors
        eps, shape, cl, nd, order = ctx.conf
        g = torch.empty_like(x)
        _launch("fold_relu", shape, cl, nd, grad_out.contiguous(memory_format=order), x, stats[2], stats[3], g)
        return *_norm_backward(g, x, stats, w, eps), None, None


@functools.cache
def _device_ok(device):
    if device.type == "mps":
        return _metal.available()
    return device.type == "cuda" and _platform.has_triton() and torch.cuda.get_device_capability(device) >= (7, 0)


class FusedBlock(nn.Sequential):
    """nn.Sequential(BatchNorm, ReLU, Conv with reflect padding), run as one operation and the convolution when training."""

    def forward(self, x):
        norm, _, conv = self
        pads = tuple(conv.padding)
        if not (norm.training and torch.is_grad_enabled() and not torch.compiler.is_compiling() and _device_ok(x.device)
                and x.dtype in (torch.float32, torch.float16) and x.dim() == len(pads) + 2 and x.numel() < 2 ** 30
                and not (x.is_cuda and x.dim() == 5 and x.dtype == torch.float16)   # layers are 2 to 6% faster there
                and all(p < n for p, n in zip(pads, x.shape[2:]))):
            return super().forward(x)
        y, mean, spread = _NormReluPad.apply(x, norm.weight, norm.bias, norm.eps, pads)
        n = x.numel() // x.shape[1]
        with torch.no_grad():                                   # running statistics, as PyTorch updates them
            var = spread if x.is_mps else spread.pow(-2) - norm.eps
            norm.num_batches_tracked.add_(1)
            norm.running_mean.lerp_(mean, norm.momentum)
            norm.running_var.lerp_(var * n / max(n - 1, 1), norm.momentum)
        return conv_nd(y, conv.weight, conv.bias, conv.stride, 0, conv.dilation, conv.groups)


def _fusable(m):
    if type(m) is not nn.Sequential or len(m) != 3:
        return False
    norm, act, conv = m
    return (isinstance(norm, (nn.BatchNorm2d, nn.BatchNorm3d)) and norm.affine and norm.track_running_stats
            and norm.momentum is not None and type(act) is nn.ReLU and isinstance(conv, (nn.Conv2d, nn.Conv3d))
            and conv.padding_mode == "reflect" and not isinstance(conv.padding, str) and any(conv.padding))


def fuse(model: nn.Module, undo: bool = False) -> nn.Module:
    """Run every batch norm + ReLU + reflect-padded convolution of ``model`` (an ``nn.Sequential`` of just those
    three) as one operation in training; returns the model.

    Like convert, it changes classes only: modules, parameters, and state_dict stay, and ``undo=True`` switches back.
    Evaluation is unchanged, and so is training under torch.compile, which is faster still. Forward hooks on the three
    layers do not run while a block is fused."""
    for m in model.modules():
        if undo and type(m) is FusedBlock:
            m.__class__ = nn.Sequential
        elif not undo and _fusable(m):
            m.__class__ = FusedBlock
    return model
