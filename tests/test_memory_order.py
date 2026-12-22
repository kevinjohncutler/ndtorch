"""A model gives the same outputs and gradients in channels-first and channels-last order, eager and compiled."""
import copy

import pytest
import torch
import torch.nn as nn

import ndtorch

GPU = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
pytestmark = pytest.mark.skipif(GPU is None, reason="needs a GPU")
ORDER = {2: torch.channels_last, 3: torch.channels_last_3d}


def layers(dim):
    # no bias before a norm: its gradient is zero, so only rounding would be compared
    conv, norm, pool = ((nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d) if dim == 2 else (nn.Conv3d, nn.BatchNorm3d, nn.MaxPool3d))
    same = dict(padding=1, padding_mode="reflect")
    return {"conv": conv(4, 6, 3, padding=1), "reflect": conv(4, 6, 3, **same), "point": conv(4, 6, 1), "norm": norm(4),
            "pool": pool(2), "upsample": nn.Upsample(scale_factor=2),
            "block": nn.Sequential(norm(4), nn.ReLU(), conv(4, 6, 3, bias=False, **same), norm(6), nn.ReLU(), conv(6, 4, 1))}


def results(model, x, amp, compiled, order=None):
    """Output, input gradient, and parameter gradients."""
    model = ndtorch.convert(copy.deepcopy(model)).to(GPU).train()
    x = x.to(GPU)
    if order is not None:
        model, x = model.to(memory_format=order), x.to(memory_format=order)
    x = x.detach().requires_grad_()
    run = torch.compile(model) if compiled else model
    with torch.autocast(GPU, dtype=torch.float16, enabled=amp):
        y = run(x)
    grad = torch.randn(y.shape, generator=torch.Generator().manual_seed(1)).to(y)
    if order is not None:
        grad = grad.to(memory_format=order)
    return [t.detach().float().cpu() for t in (y, *torch.autograd.grad(y, [x, *model.parameters()], grad))]


def check(dim, name, amp, compiled):
    torch.manual_seed(0)
    model, x = layers(dim)[name], torch.randn(3, 4, *(24,) * dim)
    want = results(model, x, amp, False)
    for got, ref in zip(results(model, x, amp, compiled, ORDER[dim]), want):
        assert (got - ref).norm() <= (2e-2 if amp else 1e-4) * ref.norm()


@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "amp"])
@pytest.mark.parametrize("name", ["conv", "reflect", "point", "norm", "pool", "upsample", "block"])
@pytest.mark.parametrize("dim", [2, 3])
def test_channels_last_matches_channels_first(dim, name, amp):
    """The Metal batch norm once read a channels-last input as channels-first in its backward pass."""
    check(dim, name, amp, compiled=False)


@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "amp"])
@pytest.mark.parametrize("dim", [2, 3])
def test_compiled_channels_last_matches_channels_first(dim, amp):
    check(dim, "block", amp, compiled=True)
