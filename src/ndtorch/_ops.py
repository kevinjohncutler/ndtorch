"""ndtorch's own kernels registered as PyTorch custom ops, so torch.compile can trace models that
use them: each kernel is one opaque, differentiable node with a shape-only fake implementation.

    ndtorch::conv                                                (a whole planned convolution, with its gradient)
    ndtorch::pad                                                 (padding with an ordered backward)
    ndtorch::conv_forward / conv_input_grad / conv_weight_grad   (one pass; impl name chooses the kernel)
    ndtorch::batch_norm_metal / batch_norm_metal_backward
    ndtorch::grid_sample_metal / grid_sample_metal_backward
"""
from __future__ import annotations

import hashlib
from importlib.resources import files
from typing import Optional

import torch


Tensor = torch.Tensor

# Every operator with a gradient takes this as its last argument. The compile cache knows an operator only by its name
# and arguments, but stores the traced backward: without a fingerprint of the code, an entry written by another
# version of ndtorch would run that version's backward.
CODE = hashlib.sha256(b"".join(files("ndtorch").joinpath(f).read_bytes()
                               for f in ("_ops.py", "conv.py", "layers.py", "sample.py"))).hexdigest()[:16]


# ------------------------------------------------------------------------------------------
# Convolution passes. `impl` names an implementation of the matching dispatch.Op, or CL: the measured cuDNN plan of a
# channels-last convolution, whose result is channels-last too.
CL = "cudnn_channels_last"


def _call(op, impl, *args):
    if impl != CL:
        return op.impls[impl][0](*args).contiguous()
    from . import cudnn_tuned as ct
    fn = {"conv_forward": ct.forward, "conv_input_grad": ct.input_grad, "conv_weight_grad": ct.weight_grad}[op.name]
    return ct.to_channels_last(fn(*(ct.to_channels_last(a) if isinstance(a, Tensor) and a.dim() > 1 else a for a in args),
                                  cl=True))


def _new(like, impl, *shape):
    order = {4: torch.channels_last, 5: torch.channels_last_3d}[len(shape)] if impl == CL else torch.contiguous_format
    return torch.empty(shape, dtype=like.dtype, device=like.device, memory_format=order)


@torch.library.custom_op("ndtorch::conv_forward", mutates_args=())
def conv_forward(impl: str, x: Tensor, weight: Tensor, bias: Optional[Tensor],
                 padding: list[int], dilation: list[int]) -> Tensor:
    from .conv import conv_forward as op
    return _call(op, impl, x, weight, bias, tuple(padding), tuple(dilation))


@conv_forward.register_fake
def _(impl, x, weight, bias, padding, dilation):
    out = [s + 2 * p - d * (k - 1) for s, p, d, k in zip(x.shape[2:], padding, dilation, weight.shape[2:])]
    return _new(x, impl, x.shape[0], weight.shape[0], *out)


@torch.library.custom_op("ndtorch::conv_input_grad", mutates_args=())
def conv_input_grad(impl: str, grad_out: Tensor, weight: Tensor, in_size: list[int],
                    padding: list[int], dilation: list[int]) -> Tensor:
    from .conv import conv_input_grad as op
    return _call(op, impl, grad_out, weight, tuple(in_size), tuple(padding), tuple(dilation))


@conv_input_grad.register_fake
def _(impl, grad_out, weight, in_size, padding, dilation):
    return _new(grad_out, impl, grad_out.shape[0], weight.shape[1], *in_size)


@torch.library.custom_op("ndtorch::conv_weight_grad", mutates_args=())
def conv_weight_grad(impl: str, x: Tensor, grad_out: Tensor, kernel_size: list[int],
                     padding: list[int], dilation: list[int]) -> Tensor:
    from .conv import conv_weight_grad as op
    return _call(op, impl, x, grad_out, tuple(kernel_size), tuple(padding), tuple(dilation))


@conv_weight_grad.register_fake
def _(impl, x, grad_out, kernel_size, padding, dilation):
    return _new(x, impl, grad_out.shape[1], x.shape[1], *kernel_size)


# A planned convolution as one operator with its own gradient. PyTorch's compile cache skips every graph that holds a
# custom autograd Function, so conv_nd uses this instead of conv._ConvNd while compiling. The backward is traced, so
# its passes still appear in the graph as PyTorch's or ndtorch's own kernels.
@torch.library.custom_op("ndtorch::conv", mutates_args=())
def conv(plan: str, x: Tensor, weight: Tensor, bias: Optional[Tensor], padding: list[int], dilation: list[int],
         code: str) -> Tensor:
    from .conv import conv_forward as op
    return _call(op, plan.split(",")[0], x, weight, bias, tuple(padding), tuple(dilation))


@conv.register_fake
def _(plan, x, weight, bias, padding, dilation, code):
    out = [s + 2 * p - d * (k - 1) for s, p, d, k in zip(x.shape[2:], padding, dilation, weight.shape[2:])]
    return _new(x, plan, x.shape[0], weight.shape[0], *out)


def _conv_setup(ctx, inputs, output):
    plan, x, weight, bias, padding, dilation, _ = inputs
    ctx.save_for_backward(x, weight)
    ctx.conf = (tuple(padding), tuple(dilation), bias is not None, tuple(plan.split(",")))


def _conv_backward(ctx, grad_out):
    from .conv import CUDNN_PLAN, conv_backward
    x, weight = ctx.saved_tensors
    padding, dilation, has_bias, plan = ctx.conf
    cl = plan == (CL,)
    if not cl:
        grad_out = grad_out.contiguous()
    _, need_x, need_w, need_b, *_ = ctx.needs_input_grad
    return (None, *conv_backward(grad_out, x, weight, padding, dilation, CUDNN_PLAN if cl else plan, cl,
                                 (need_x, need_w, has_bias and need_b)), None, None, None)


conv.register_autograd(_conv_backward, setup_context=_conv_setup)


# Padding with the ordered backward of layers._PadOrdered, for the same reason. The backward is traced and fused.
@torch.library.custom_op("ndtorch::pad", mutates_args=())
def pad(x: Tensor, pads: list[int], mode: str, code: str) -> Tensor:
    from .layers import _pad_forward
    return _pad_forward(x, _pairs(pads), mode).contiguous()


def _pairs(pads):
    return tuple(zip(pads[::2], pads[1::2]))


@pad.register_fake
def _(x, pads, mode, code):
    return x.new_empty(*x.shape[:2], *[n + before + after for n, (before, after) in zip(x.shape[2:], _pairs(pads))])


def _pad_setup(ctx, inputs, output):
    ctx.conf = _pairs(inputs[1]), inputs[2]


def _pad_backward(ctx, grad_out):
    from .layers import _pad_adjoint_sliced
    return _pad_adjoint_sliced(grad_out, *ctx.conf), None, None, None


pad.register_autograd(_pad_backward, setup_context=_pad_setup)


def _trace_pad_through():
    """While the compiler records a graph, show it PyTorch's padding instead of the operator, so the padding can be
    merged with its neighbors (a sealed operator made mixed-precision steps 2% slower on NVIDIA GPUs)."""
    try:
        from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode
    except ImportError:
        return
    from .layers import _pad_forward

    @pad.register_torch_dispatch(ProxyTorchDispatchMode)
    def _(mode, func, types, args=(), kwargs=None):
        x, pads, pad_mode, _ = args
        with mode:
            return _pad_forward(x, _pairs(pads), pad_mode)


_trace_pad_through()


# ------------------------------------------------------------------------------------------
# Metal batch norm (training statistics). Returns y and the (4, C) fp32 stats
# [mean, biased var, scale, shift]; the backward returns dx, dweight, dbias.
@torch.library.custom_op("ndtorch::batch_norm_metal", mutates_args=())
def batch_norm_metal(x: Tensor, weight: Optional[Tensor], bias: Optional[Tensor], eps: float, code: str) -> tuple[Tensor, Tensor]:
    from .layers import _batch_norm_metal_forward
    return _batch_norm_metal_forward(x, weight, bias, eps)


@batch_norm_metal.register_fake
def _(x, weight, bias, eps, code):
    return torch.empty_like(x), x.new_empty(4, x.shape[1], dtype=torch.float32)


@torch.library.custom_op("ndtorch::batch_norm_metal_backward", mutates_args=())
def batch_norm_metal_backward(grad_out: Tensor, x: Tensor, stats: Tensor, eps: float) -> tuple[Tensor, Tensor, Tensor]:
    from .layers import _batch_norm_metal_backward
    return _batch_norm_metal_backward(grad_out, x, stats, eps)


@batch_norm_metal_backward.register_fake
def _(grad_out, x, stats, eps):
    C = x.shape[1]
    return torch.empty_like(x), x.new_empty(C, dtype=torch.float32), x.new_empty(C, dtype=torch.float32)


def _bn_setup(ctx, inputs, output):
    x, weight, bias, eps, _ = inputs
    ctx.save_for_backward(x, output[1])
    ctx.eps = eps
    ctx.has_weight, ctx.has_bias = weight is not None, bias is not None
    ctx.wdtype = weight.dtype if weight is not None else x.dtype


def _bn_backward(ctx, grad_y, grad_stats):
    x, stats = ctx.saved_tensors
    dx, dw, db = batch_norm_metal_backward(grad_y.contiguous(), x, stats, ctx.eps)
    return (dx, dw.to(ctx.wdtype) if ctx.has_weight else None,
            db.to(ctx.wdtype) if ctx.has_bias else None, None, None)


batch_norm_metal.register_autograd(_bn_backward, setup_context=_bn_setup)


# ------------------------------------------------------------------------------------------
# Metal grid_sample (N-D). Backward returns (dx, dgrid).
@torch.library.custom_op("ndtorch::grid_sample_metal", mutates_args=())
def grid_sample_metal(x: Tensor, grid: Tensor, mode: str, padding_mode: str, align_corners: bool, code: str) -> Tensor:
    from .sample import _grid_sample_metal_forward
    return _grid_sample_metal_forward(x, grid, mode, padding_mode, align_corners).clone()


@grid_sample_metal.register_fake
def _(x, grid, mode, padding_mode, align_corners, code):
    return x.new_empty(x.shape[0], x.shape[1], *grid.shape[1:-1])


@torch.library.custom_op("ndtorch::grid_sample_metal_backward", mutates_args=())
def grid_sample_metal_backward(grad_out: Tensor, x: Tensor, grid: Tensor, mode: str, padding_mode: str,
                               align_corners: bool, want_grid: bool) -> tuple[Tensor, Tensor]:
    from .sample import _grid_sample_metal_backward
    return _grid_sample_metal_backward(grad_out, x, grid, mode, padding_mode, align_corners, want_grid)


@grid_sample_metal_backward.register_fake
def _(grad_out, x, grid, mode, padding_mode, align_corners, want_grid):
    return torch.empty_like(x), torch.empty_like(grid)


def _gs_setup(ctx, inputs, output):
    x, grid, mode, padding_mode, align_corners, _ = inputs
    ctx.save_for_backward(x, grid)
    ctx.conf = (mode, padding_mode, align_corners)


def _gs_backward(ctx, grad_out):
    x, grid = ctx.saved_tensors
    dx, dgrid = grid_sample_metal_backward(grad_out.contiguous(), x, grid, *ctx.conf, ctx.needs_input_grad[1])
    return (dx if ctx.needs_input_grad[0] else None, dgrid if ctx.needs_input_grad[1] else None, None, None, None, None)


grid_sample_metal.register_autograd(_gs_backward, setup_context=_gs_setup)
