"""Compile and cache ndtorch's Metal kernels (runtime-compiled: no build step)."""
from __future__ import annotations

import atexit
import functools
import subprocess
from importlib.resources import files

import torch

DTYPE_NAME = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}


def available() -> bool:
    return torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")


@functools.cache
def library(name: str):
    """The compiled kernels/<name>.metal library."""
    return torch.mps.compile_shader(files("ndtorch.kernels").joinpath(f"{name}.metal").read_text())


@functools.cache
def tensor_ops() -> bool:
    """Whether this Mac can build the kernels that use Metal's tensor operations (shifted_conv, conv3d_forward).

    They need macOS 26 and a GPU driver that supports them; virtual machines may not. Building one of each kind
    is the only reliable check. Without them the convolution rules fall back to PyTorch's kernels.
    """
    if not available():
        return False
    try:
        shifted = library("shifted_conv")
        return all(getattr(lib, name) is not None for lib, name in (
            (shifted, "shifted_forward_float_32x128_4"), (shifted, "shifted_wgrad_float_32x32_4"),
            (library("conv3d_forward"), "conv3d_mpp_float_32x8x8_2_nobias")))
    except Exception:   # a compiler or driver error: RuntimeError, or SyntaxError from the Metal compiler
        return False


@functools.cache
def gpu_cores() -> int:
    try:
        return int(torch._C._mps_get_core_count())
    except Exception:
        try:
            out = subprocess.check_output(["system_profiler", "SPDisplaysDataType"], text=True, timeout=10)
            return int(next(l for l in out.splitlines() if "Total Number of Cores" in l).split(":")[1])
        except Exception:
            return 32


_EVENT = None


def commit():
    """Hand the queued work to the GPU now.

    PyTorch commits its MPS command buffer as its own ops are issued, but kernels launched through
    torch.mps.compile_shader do not, so a run of them makes the whole step queue up while the GPU
    idles (measured: a 2D UNet step with every BatchNorm on Metal took 210 ms instead of 192 ms).
    Recording an event commits the buffer without waiting for it.
    """
    global _EVENT
    if _EVENT is None:
        _EVENT = torch.mps.Event()
    _EVENT.record()


@atexit.register
def _release_event():
    global _EVENT
    _EVENT = None


def int32(values, device) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.int32, device=device)
