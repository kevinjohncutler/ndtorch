"""Facts about the hardware a tensor lives on, computed once per process."""
from __future__ import annotations

import functools
import re
import subprocess

import torch


@functools.cache
def apple_generation() -> int:
    """M-series generation (1 for M1 ... 5 for M5); 0 if unknown."""
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
        m = re.search(r"Apple M(\d+)", brand)
        return int(m.group(1)) if m else 0
    except Exception:
        return 0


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
    try:
        import triton  # noqa: F401
        return True
    except ImportError:
        return False


def describe() -> str:
    """One line naming this machine's accelerator, for benchmark records."""
    if torch.cuda.is_available():
        return f"{torch.cuda.get_device_name(0)} (sm_{''.join(map(str, _cuda_capability(0)))})"
    if torch.backends.mps.is_available():
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            return "Apple GPU"
    return "CPU"
