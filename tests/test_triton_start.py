"""Triton is installed with PyTorch on Linux, but cannot start without a C compiler and the Python headers."""
import sys
import types

import pytest
import torch

from ndtorch import _platform, triton_conv, triton_forward, triton_pad

CACHED = (_platform.has_triton, triton_forward._has_triton, triton_pad._has_triton)


@pytest.fixture
def broken_triton(monkeypatch):
    class Active:
        def get_current_device(self):
            raise RuntimeError("gcc: Python.h: No such file or directory")

    triton = types.ModuleType("triton")
    triton.runtime = types.ModuleType("triton.runtime")
    triton.runtime.driver = types.SimpleNamespace(active=Active())
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.runtime", triton.runtime)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for f in CACHED:
        f.cache_clear()
    yield
    for f in CACHED:
        f.cache_clear()


def test_kernels_stay_off(broken_triton):
    with pytest.warns(UserWarning, match="C compiler"):
        assert not _platform.has_triton()
    assert not triton_forward._has_triton() and not triton_pad._has_triton()
    assert not triton_conv.available(types.SimpleNamespace(device=torch.device("cuda")))
