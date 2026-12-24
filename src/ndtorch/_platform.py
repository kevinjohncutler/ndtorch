"""Facts about the hardware a tensor lives on, computed once per process."""
from __future__ import annotations

import functools
import re
import subprocess
import warnings

import torch


@functools.cache
def apple_chip() -> str:
    """The chip's name, such as "Apple M1 Ultra"."""
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return "Apple GPU"


@functools.cache
def apple_generation() -> int:
    """M-series generation (1 for M1 ... 5 for M5); 0 if unknown."""
    m = re.search(r"Apple M(\d+)", apple_chip())
    return int(m.group(1)) if m else 0


@functools.cache
def _cuda_capability(index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(index)


def cuda_capability(device: torch.device) -> tuple[int, int]:
    return _cuda_capability(device.index if device.index is not None else torch.cuda.current_device())


@functools.cache
def cudnn_version() -> int:
    try:
        return int(torch.backends.cudnn.version() or 0)
    except Exception:
        return 0


@functools.cache
def has_triton() -> bool:
    """Whether Triton kernels can run, not only be imported.

    PyTorch's Linux wheels bring Triton along, but its first launch compiles a small C file, which needs a C compiler and
    the headers of this Python. Where one of them is missing, that launch raises, so start Triton here once and let the
    callers use PyTorch's own operators instead."""
    try:
        import triton  # noqa: F401
        from triton.runtime import driver
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return True
    try:
        driver.active.get_current_device()
        return True
    except Exception as exc:
        warnings.warn(f"Triton cannot start ({type(exc).__name__}), so PyTorch's own operators run instead of the faster "
                      "kernels. Triton needs a C compiler and the Python headers, for example: apt install gcc python3-dev",
                      stacklevel=2)
        return False


def describe() -> str:
    """One line naming this machine's accelerator, for benchmark records."""
    if torch.cuda.is_available():
        return f"{torch.cuda.get_device_name(0)} (sm_{''.join(map(str, _cuda_capability(0)))})"
    if torch.backends.mps.is_available():
        return apple_chip()
    return "CPU"
