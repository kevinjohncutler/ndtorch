"""Every implementation choice ndtorch makes, one function per op.

Each rule gets the op's arguments and returns the name of the implementation to run. Rules are
cheap (a few attribute reads) and only return eligible implementations. They are written from
bench/sweep.py on every platform tested; the comments cite the measurements. The baseline is PyTorch's
op, on CUDA with Omnipose's cuDNN settings (deterministic, no autotuning, no TF32).

Platforms measured (December 2026): Apple M1 Ultra, Apple M5 Max, RTX 4090
(sm_89), RTX 5060 Ti (sm_120), TITAN RTX (sm_75), GTX 1070 (sm_61).
"""
from __future__ import annotations

import math

import torch

from . import _metal, _platform

_METAL_DTYPES = tuple(_metal.DTYPE_NAME)


def _mps(t) -> bool:
    return t.device.type == "mps"


def _metal_ready(*tensors) -> bool:
    t0 = tensors[0]
    return (_mps(t0) and _metal.available()
            and all(t.dtype == t0.dtype and t.dtype in _METAL_DTYPES and t.device == t0.device for t in tensors))


def _spatial(x) -> int:
    return x.dim() - 2


def _no_bf16_hardware(t) -> bool:
    """bfloat16 is emulated in fp32 on the M1 (measured); M5 runs it natively."""
    return t.dtype == torch.bfloat16 and _mps(t) and _platform.apple_generation() < 5


# ------------------------------------------------------------------------------------------
# Convolution: one plan for all three passes, decided at forward time from a ConvSpec.
# Architectures where the Triton weight gradient was measured faster END TO END (a whole
# training step). Unmeasured architectures use PyTorch: parity by construction.
_TRITON_WGRAD_FP32: set = set()     # candidate (7, 5): kernel-level 1.14-1.33x on the TITAN RTX
_TRITON_WGRAD_K1_FP16: set = set()  # candidate (7, 5): kernel-level 4.7x at 32->4 ch 64^3


def _triton_wgrad(spec) -> bool:
    if spec.device != "cuda" or not _platform.has_triton():
        return False
    if spec.dtype == torch.float16 and all(k == 1 for k in spec.kernel_size):
        return spec.arch in _TRITON_WGRAD_K1_FP16
    return (spec.dtype == torch.float32 and spec.arch in _TRITON_WGRAD_FP32 and 2 <= spec.nd <= 3
            and spec.c_in >= 16 and not torch.backends.cuda.matmul.allow_tf32)


def _same_wgrad(spec) -> bool:
    """cuDNN's deterministic weight gradient picks a slow algorithm for Omnipose's
    reflect-pad-then-convolve layers (padding=0 on a padded input); the same layer posed with
    'same' padding and a zero-bordered grad_out is exact and fast. Measured only on the GTX 1070
    (sm_61, cuDNN 9, deterministic)."""
    if spec.device != "cuda" or spec.arch != (6, 1) or not spec.cudnn or not spec.cudnn[0] or spec.nd != 3:
        return False
    if not all(k % 2 == 1 and p < d * (k - 1) // 2 for k, p, d in zip(spec.kernel_size, spec.padding, spec.dilation)):
        return False
    positions = math.prod(s - (k - 1) * d + 2 * p for s, k, d, p in zip(spec.in_size, spec.kernel_size, spec.dilation, spec.padding))
    if positions >= 64 ** 3 and spec.c_in >= 32:
        return True                   # fp32 3.2-3.7x, fp16 1.3-4.0x (2 x 32-64 ch at 64^3)
    # First layer (1 -> 32 ch at 64^3): not robust. cuDNN 9.10 gave 1.64x at batch 2 but 0.60x at
    # batch 4 (its deterministic choice changes with batch), and torch 2.4.1's cuDNN 0.59x: left on PyTorch.
    return (spec.dtype == torch.float16 and positions >= 32 ** 3 and spec.c_in >= 64
            and spec.c_out <= 64)     # fp16 1.9-2.2x (2 x 64-128 -> 64 ch at 32^3)


def _flipped_dgrad_cuda(spec) -> bool:
    """cuDNN's DETERMINISTIC input gradient is very slow for some 3D layers; PyTorch's forward
    convolution with the flipped kernel computes the same thing exactly. Measured on the RTX 5060 Ti
    (sm_120, cuDNN 9, deterministic, TF32 off)."""
    if spec.device != "cuda" or spec.arch not in ((12, 0), (8, 9), (7, 5)) or not spec.cudnn or not spec.cudnn[0]:
        return False
    if spec.nd != 3 or max(spec.kernel_size) > 3 or not spec.transposed_padding_ok:
        return False
    out = [s - (k - 1) * d + 2 * p for s, k, d, p in zip(spec.in_size, spec.kernel_size, spec.dilation, spec.padding)]
    positions = math.prod(out)
    if spec.arch == (7, 5):
        # TITAN RTX, fp16 (Turing has no bf16 tensor cores): 1.16-1.61x on every layer at >= 32^3
        # with >= 32 input channels; at 16^3 and below it is mixed. fp32 ties.
        return spec.dtype == torch.float16 and positions >= 32 ** 3 and spec.c_in >= 32
    if spec.arch == (8, 9):
        # RTX 4090, fp32 with TF32 off, batch 2 and 4: 1.9-2.0x at 32 -> 32 ch 64^3 and 1.8-1.9x at
        # 32 -> 64 ch 32^3; 64 -> 64 ties, 128 -> 64 and every 16^3 layer lose; fp16 ties.
        if spec.dtype != torch.float32 or spec.cudnn[2] or spec.c_in < 32:
            return False
        return (positions >= 64 ** 3 and spec.c_in == spec.c_out) or (32 ** 3 <= positions < 64 ** 3 and spec.c_in < spec.c_out)
    if spec.dtype in (torch.float16, torch.bfloat16):
        # fp16/bf16: 1.6-2.6x at 64^3 with >= 32 input channels; the first layer (1 -> 32) lost
        # (0.65x with padding=1), and its input gradient is never needed in training anyway
        return positions >= 64 ** 3 and spec.c_in >= 32
    if spec.dtype != torch.float32 or spec.cudnn[2]:
        return False                  # measured with TF32 off
    if 32 ** 3 <= positions < 64 ** 3:
        return True                   # 6.4-7.2x (32-128 ch at 32^3)
    if positions >= 64 ** 3:
        return spec.c_in == spec.c_out and spec.c_in >= 32   # 2.0x at 32 -> 32 ch; 64 -> 32 ties
    return spec.c_in == 64 and spec.c_out == 128              # 16^3: 3.1x only for 64 -> 128


def _triton_wgrad_fp32_3d(spec) -> bool:
    """Packed Triton weight gradient vs cuDNN's deterministic fp32 (TF32 off). RTX 5060 Ti:
    1.16x at 32 ch 64^3, 1.51x at 64 -> 32 ch 64^3, 1.42x at 64 ch 32^3; slower at <= 16^3.
    RTX 4090: 1.78x at 32 ch and 64 -> 32 ch 64^3, 1.48x at 64 ch 32^3; slower at <= 16^3.
    TITAN RTX: equal channel counts only (below)."""
    if spec.device != "cuda" or spec.arch not in ((12, 0), (8, 9), (7, 5)) or not _platform.has_triton():
        return False
    if spec.dtype != torch.float32 or not spec.cudnn or not spec.cudnn[0] or spec.cudnn[2] or spec.nd != 3:
        return False
    out = [s - (k - 1) * d + 2 * p for s, k, d, p in zip(spec.in_size, spec.kernel_size, spec.dilation, spec.padding)]
    if spec.arch == (7, 5) and spec.c_in != spec.c_out:
        return False                  # TITAN RTX: 2.2x at 32 ch 64^3, 1.8x at 64 ch 32^3, but 0.96x at 64 -> 32
    return math.prod(out) >= 32 ** 3 and spec.c_in >= 32 and max(spec.c_in, spec.c_out) <= 64


def _triton_rows_wgrad(spec) -> bool:
    """Row-wise Triton weight gradient in fp16/bf16 (tensor cores), deterministic cuDNN.
    RTX 5060 Ti: 1x1x1 at 64^3 4.7-6.3x; 2D 32 ch at 256^2 1.6x, 64 ch at 128^2 1.2x.
    RTX 4090: 2D 32 ch at 256^2 2.2x (0.15 vs 0.34 ms); 64 ch at 128^2 ties, smaller loses."""
    if spec.device != "cuda" or spec.arch not in ((12, 0), (8, 9)) or not _platform.has_triton():
        return False
    if spec.dtype not in (torch.float16, torch.bfloat16) or not spec.cudnn or not spec.cudnn[0]:
        return False
    out = [s - (k - 1) * d + 2 * p for s, k, d, p in zip(spec.in_size, spec.kernel_size, spec.dilation, spec.padding)]
    positions = math.prod(out)
    if spec.arch == (8, 9):
        return spec.nd == 2 and max(spec.kernel_size) > 1 and positions >= 192 ** 2 and spec.c_in >= 32 and spec.c_out <= 64
    if all(k == 1 for k in spec.kernel_size):
        return spec.nd == 3 and positions >= 64 ** 3
    return spec.nd == 2 and positions >= 128 ** 2 and spec.c_in >= 32 and spec.c_out <= 64


def conv_plan(spec):
    """(forward, input_grad, weight_grad) for a stride-1, ungrouped convolution."""
    # Forward: PyTorch's (cuDNN; Apple's MPP conv kernels) was fastest on every platform and shape
    # measured, 2D to 4D (4D = sum of 3D convolutions). conv_nd relies on this: without a gradient
    # it calls PyTorch directly and skips the plan (tests/test_conv.py pins it).
    forward = "torch"

    input_grad = "torch"
    if _flipped_dgrad_cuda(spec):
        input_grad = "torch_flipped"
    if spec.device == "mps" and spec.nd >= 3:
        if all(k == 1 for k in spec.kernel_size) and spec.metal_ready:
            input_grad = "metal"          # M1: 2.06 vs 2.13 ms fp32, 1.68 vs 2.18 bf16 (32->4, 64^3)
        elif spec.transposed_padding_ok:
            input_grad = "torch_flipped"  # M1: 2.2-3.6x over PyTorch's input grad in 3D, 1.0x in 4D
    # CUDA: PyTorch, except the measured cases in _flipped_dgrad_cuda.

    weight_grad = "torch"
    if _triton_wgrad(spec):
        weight_grad = "triton"
    elif _same_wgrad(spec):
        weight_grad = "torch_same"
    elif _triton_wgrad_fp32_3d(spec):
        weight_grad = "triton"
    elif _triton_rows_wgrad(spec):
        weight_grad = "triton_rows"
    elif spec.device == "mps" and spec.nd >= 3 and spec.metal_ready:
        # "shifted" (Apple's bmm) is never planned: inside a training step its result varied from
        # run to run on the M1 (alone it repeats), and the Metal kernel, which sums in a fixed
        # order, is within 5 ms of it everywhere: 1 -> 32 ch 4x64^3 M1 14.5 vs 9.8 ms, M5 13.1 vs
        # 14.1; 1x1x1 64 -> 32 ch 4x64^3 M1 5.8 vs 6.2, M5 10.3 vs 13.1; PyTorch's take 135-170 ms.
        if spec.dtype == torch.bfloat16 and spec.arch[0] < 5 and spec.c_out >= 128:
            weight_grad = "torch"         # M1 has no bf16 hardware: 2.88 (torch) vs 3.78 ms at 256 ch
        else:
            weight_grad = "metal"         # M1: 1.05-12x over PyTorch in 3D and 4D
    # 2D on MPS: PyTorch 2-2.5x faster than ours (M1). CUDA: cuDNN unless Triton was verified.
    return forward, input_grad, weight_grad


def _conv_spec(x, weight, padding, dilation):
    from .conv import ConvSpec
    return ConvSpec.of(x, weight, padding, dilation)


def conv_forward(x, weight, bias, padding, dilation):
    from .conv import conv_plan
    return conv_plan(_conv_spec(x, weight, padding, dilation))[0]


def conv_input_grad(grad_out, weight, in_size, padding, dilation):
    from .conv import ConvSpec, conv_plan
    from . import _platform
    dev = grad_out.device.type
    arch = (_platform.cuda_capability(grad_out.device) if dev == "cuda"
            else (_platform.apple_generation(),) if dev == "mps" else ())
    from .conv import _cudnn_flags
    spec = ConvSpec(dev, arch, grad_out.dtype, grad_out.shape[0], weight.shape[1], weight.shape[0],
                    tuple(in_size), tuple(weight.shape[2:]), tuple(padding), tuple(dilation),
                    _cudnn_flags() if dev == "cuda" else ())
    return conv_plan(spec)[1]


def conv_weight_grad(x, grad_out, kernel_size, padding, dilation):
    from .conv import ConvSpec, conv_plan
    from . import _platform
    dev = x.device.type
    arch = (_platform.cuda_capability(x.device) if dev == "cuda"
            else (_platform.apple_generation(),) if dev == "mps" else ())
    from .conv import _cudnn_flags
    spec = ConvSpec(dev, arch, x.dtype, x.shape[0], x.shape[1], grad_out.shape[1],
                    tuple(x.shape[2:]), tuple(kernel_size), tuple(padding), tuple(dilation),
                    _cudnn_flags() if dev == "cuda" else ())
    return conv_plan(spec)[2]


# ------------------------------------------------------------------------------------------
# Layers
def _reproducible() -> bool:
    """The caller asked for run-to-run identical results (Omnipose sets the cuDNN flag)."""
    return torch.backends.cudnn.deterministic or torch.are_deterministic_algorithms_enabled()


def pad(x, pads, mode):
    if mode != "constant" and x.is_cuda and _spatial(x) <= 3 and not torch.compiler.is_compiling():
        from .cudnn_tuned import is_channels_last
        if is_channels_last(x):
            return "ordered"          # keeps channels-last; PyTorch's pad reads and writes channels-first only
    if mode in ("reflect", "replicate") and x.is_cuda and x.requires_grad and _reproducible():
        return "ordered"              # PyTorch's CUDA backward varies run to run; speed is at parity
    if mode == "constant" or _spatial(x) <= 3:
        return "torch"                # PyTorch 1.5-2x faster than the generic version up to 3D
    return "folded"                   # 4D: folded 1.5-2x faster than generic everywhere


def max_pool(x, kernel_size):
    return "torch" if _spatial(x) <= 3 else "generic"   # 4D: generic and folded within 10%


def upsample_nearest(x, scale_factor):
    if x.is_cuda and _spatial(x) == 3 and not torch.compiler.is_compiling():
        from .cudnn_tuned import is_channels_last
        if is_channels_last(x):
            return "cl_rows"          # PyTorch's 3D nearest upsampling is channels-first only (2D has NHWC kernels)
    if torch.compiler.is_compiling() and x.requires_grad and (_mps(x) or x.is_cuda and _reproducible()):
        # torch.compile turns PyTorch's backward into a scatter of racing adds; this one's is a sum over each block
        return "generic"
    if _mps(x) and _spatial(x) >= 3 and x.requires_grad:
        return "pooled"               # PyTorch's 3D backward varies run to run on Apple GPUs; M5 0.74-2x
    if _spatial(x) <= 3:
        return "torch"
    if x.device.type == "cuda" and _platform.cuda_capability(x.device)[0] >= 7:
        return "generic"              # 4090 1.03 vs 1.49 ms, TITAN RTX 1.10 vs 1.38 ms
    return "folded"                   # M1 1.6 vs 119 ms; GTX 1070 4.3 vs 5.5 ms


def batch_norm(x, module):
    # MPS variance is intermittently wrong on the M5 Max (macOS 27.2.1, torch 2.14.1); the Metal
    # kernels avoid it and are 1.2-3x faster than PyTorch's (M5). CUDA: PyTorch fastest (3x).
    if _mps(x) and (module.training or module.running_mean is None):
        return "metal" if _metal_ready(x) and x.dim() >= 3 else "stable"
    return "torch"


# ------------------------------------------------------------------------------------------
# Sampling and filters
def take(flat, index):
    # The backward is a scatter-add in which positions that name the same voxel race on CUDA and
    # MPS alike. The fixed-point one is repeatable: M1 2.0 vs 1.6 ms at 4x3x56^3, 20 vs 18 ms at
    # 128^3. On Apple GPUs always (nothing there says "repeatable"); on CUDA when asked for.
    if flat.requires_grad and (_mps(flat) or (flat.is_cuda and _reproducible())):
        return "exact"
    return "torch"


def grid_sample(x, grid, mode, padding_mode, align_corners):
    # Reproducibility requested (torch.use_deterministic_algorithms) and the image gradient is
    # needed: every GPU sampler's backward, PyTorch's included, scatters with racing adds (measured
    # 2.5e-5 run-to-run differences on MPS), so use the sorted, collision-free backward instead.
    if x.requires_grad and x.device.type != "cpu" and torch.are_deterministic_algorithms_enabled():
        return "deterministic"
    if x.dim() in (4, 5):
        return "torch"                # PyTorch fastest in 2D/3D everywhere
    if _metal_ready(x) and grid.device == x.device:
        return "metal"                # 4D on MPS: 60 vs 79 ms (M1)
    return "generic"


def gaussian_blur(x, sigma, truncate, mode):
    # separable: 2-5x faster than dense in 2D (GTX 1070), 200x+ in 3D; within 0.03 ms on 4090 2D
    return "separable"


def max_filter(x, size):
    return "torch" if _spatial(x) <= 3 else "separable"
