"""ndtorch's own kernels registered as PyTorch custom ops, so torch.compile can trace models that
use them: each kernel is one opaque, differentiable node with a shape-only fake implementation.

    ndtorch::conv_forward / conv_input_grad / conv_weight_grad   (impl name chooses the kernel)
    ndtorch::batch_norm_metal / batch_norm_metal_backward
    ndtorch::grid_sample_metal / grid_sample_metal_backward
"""
from __future__ import annotations

from typing import Optional

import torch


Tensor = torch.Tensor


# ------------------------------------------------------------------------------------------
# Convolution passes. `impl` names an implementation of the matching dispatch.Op.
@torch.library.custom_op("ndtorch::conv_forward", mutates_args=())
def conv_forward(impl: str, x: Tensor, weight: Tensor, bias: Optional[Tensor],
                 padding: list[int], dilation: list[int]) -> Tensor:
    from .conv import conv_forward as op
    return op.impls[impl][0](x, weight, bias, tuple(padding), tuple(dilation)).contiguous()


@conv_forward.register_fake
def _(impl, x, weight, bias, padding, dilation):
    out = [s + 2 * p - d * (k - 1) for s, p, d, k in zip(x.shape[2:], padding, dilation, weight.shape[2:])]
    return x.new_empty(x.shape[0], weight.shape[0], *out)


@torch.library.custom_op("ndtorch::conv_input_grad", mutates_args=())
def conv_input_grad(impl: str, grad_out: Tensor, weight: Tensor, in_size: list[int],
                    padding: list[int], dilation: list[int]) -> Tensor:
    from .conv import conv_input_grad as op
    return op.impls[impl][0](grad_out, weight, tuple(in_size), tuple(padding), tuple(dilation)).contiguous()


@conv_input_grad.register_fake
def _(impl, grad_out, weight, in_size, padding, dilation):
    return grad_out.new_empty(grad_out.shape[0], weight.shape[1], *in_size)


@torch.library.custom_op("ndtorch::conv_weight_grad", mutates_args=())
def conv_weight_grad(impl: str, x: Tensor, grad_out: Tensor, kernel_size: list[int],
                     padding: list[int], dilation: list[int]) -> Tensor:
    from .conv import conv_weight_grad as op
    return op.impls[impl][0](x, grad_out, tuple(kernel_size), tuple(padding), tuple(dilation)).contiguous()


@conv_weight_grad.register_fake
def _(impl, x, grad_out, kernel_size, padding, dilation):
    return x.new_empty(grad_out.shape[1], x.shape[1], *kernel_size)


# ------------------------------------------------------------------------------------------
# Metal batch norm (training statistics). Returns y and the (4, C) fp32 stats
# [mean, biased var, scale, shift]; the backward returns dx, dweight, dbias.
@torch.library.custom_op("ndtorch::batch_norm_metal", mutates_args=())
def batch_norm_metal(x: Tensor, weight: Optional[Tensor], bias: Optional[Tensor], eps: float) -> tuple[Tensor, Tensor]:
    from .layers import _batch_norm_metal_forward
    return _batch_norm_metal_forward(x, weight, bias, eps)


@batch_norm_metal.register_fake
def _(x, weight, bias, eps):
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
    x, weight, bias, eps = inputs
    ctx.save_for_backward(x, output[1])
    ctx.eps = eps
    ctx.has_weight, ctx.has_bias = weight is not None, bias is not None
    ctx.wdtype = weight.dtype if weight is not None else x.dtype


def _bn_backward(ctx, grad_y, grad_stats):
    x, stats = ctx.saved_tensors
    dx, dw, db = batch_norm_metal_backward(grad_y.contiguous(), x, stats, ctx.eps)
    return (dx, dw.to(ctx.wdtype) if ctx.has_weight else None,
            db.to(ctx.wdtype) if ctx.has_bias else None, None)


batch_norm_metal.register_autograd(_bn_backward, setup_context=_bn_setup)


# ------------------------------------------------------------------------------------------
# Metal grid_sample (N-D). Backward returns (dx, dgrid).
@torch.library.custom_op("ndtorch::grid_sample_metal", mutates_args=())
def grid_sample_metal(x: Tensor, grid: Tensor, mode: str, padding_mode: str, align_corners: bool) -> Tensor:
    from .sample import _grid_sample_metal_forward
    return _grid_sample_metal_forward(x, grid, mode, padding_mode, align_corners).clone()


@grid_sample_metal.register_fake
def _(x, grid, mode, padding_mode, align_corners):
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
    x, grid, mode, padding_mode, align_corners = inputs
    ctx.save_for_backward(x, grid)
    ctx.conf = (mode, padding_mode, align_corners)


def _gs_backward(ctx, grad_out):
    x, grid = ctx.saved_tensors
    dx, dgrid = grid_sample_metal_backward(grad_out.contiguous(), x, grid, *ctx.conf, ctx.needs_input_grad[1])
    return (dx if ctx.needs_input_grad[0] else None, dgrid if ctx.needs_input_grad[1] else None, None, None, None)


grid_sample_metal.register_autograd(_gs_backward, setup_context=_gs_setup)
