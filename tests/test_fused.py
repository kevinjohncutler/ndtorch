"""Batch norm + ReLU + reflect padding as one operation (ndtorch.fuse) against the separate layers."""
import copy

import pytest
import torch
import torch.nn as nn

import ndtorch
from ndtorch import fused

DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
pytestmark = pytest.mark.skipif(DEV.type == "cpu" or not fused._device_ok(torch.zeros(1, device=DEV).device),
                                reason="needs a GPU (and Triton on NVIDIA)")


def block(nd, k=3, dilation=1, c=(5, 7), **conv):
    torch.manual_seed(0)
    norm, layer = (nn.BatchNorm2d, nn.Conv2d) if nd == 2 else (nn.BatchNorm3d, nn.Conv3d)
    pad = (k - 1) * dilation // 2
    b = nn.Sequential(norm(c[0], momentum=0.05), nn.ReLU(inplace=True),
                      layer(*c, k, **{"padding": pad, "dilation": dilation, "padding_mode": "reflect", **conv}))
    with torch.no_grad():
        b[0].weight.uniform_(0.3, 2)
        b[0].bias.uniform_(-1, 1)
    return b


def close(a, b, tol=2e-5):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return torch.allclose(a, b, rtol=tol, atol=tol * float(b.abs().max()))


@pytest.mark.parametrize("shape", [(3, 5, 17, 22), (2, 5, 6, 40), (2, 5, 9, 12, 14)])
@pytest.mark.parametrize("k,dilation", [(3, 1), (5, 1), (3, 2)])
@pytest.mark.parametrize("last", [False, True], ids=["channels-first", "channels-last"])
@pytest.mark.parametrize("converted", [False, True], ids=["torch", "ndtorch"])
def test_matches_the_layers(shape, k, dilation, last, converted, monkeypatch):
    """Output, every gradient, and the running statistics, against the separate layers in float64 on the CPU."""
    ref = block(len(shape) - 2, k, dilation)
    net = nn.Sequential(copy.deepcopy(ref))
    net = ndtorch.fuse(ndtorch.convert(net) if converted else net).to(DEV)
    calls, apply = [], fused._NormReluPad.apply
    monkeypatch.setattr(fused._NormReluPad, "apply", lambda *a: calls.append(1) or apply(*a))
    x = torch.randn(shape) * 3 + 1
    order = (torch.channels_last if len(shape) == 4 else torch.channels_last_3d) if last else torch.contiguous_format
    a, b = x.double().requires_grad_(), x.to(DEV).to(memory_format=order).requires_grad_()
    ref = ref.double()
    y, z = ref(a.clone()), net(b)
    t = torch.randn(y.shape)
    (y * t.double()).sum().backward()
    (z * t.to(DEV)).sum().backward()
    assert calls and close(z, y) and close(b.grad, a.grad)
    assert all(close(p.grad, q.grad) for p, q in zip(net[0].parameters(), ref.parameters()))
    assert all(close(p, q) for p, q in zip(net[0].buffers(), ref.buffers()))


def test_mixed_precision_is_close_to_full():
    ref = block(2, c=(8, 8)).to(DEV)
    net = ndtorch.fuse(nn.Sequential(copy.deepcopy(ref)))
    x = torch.randn(2, 8, 32, 32, device=DEV)
    a, b = x.clone().requires_grad_(), x.half().requires_grad_()
    ref(a).square().mean().backward()
    with torch.autocast(DEV.type, dtype=torch.float16):
        out = net(b)
    (out.float().square().mean() * 1024).backward()
    assert out.dtype == torch.float16 and (b.grad.float() / 1024 - a.grad).norm() < 0.01 * a.grad.norm()


def test_gradients_repeat(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)      # else cuDNN's 3D input gradient varies
    net = ndtorch.fuse(ndtorch.convert(nn.Sequential(block(3, c=(8, 8)), block(3, c=(8, 4))))).to(DEV)
    x = torch.randn(2, 8, 20, 20, 20, device=DEV)

    def grads():
        return torch.autograd.grad(net(x).square().sum(), list(net.parameters()))
    first = grads()
    assert all(torch.equal(a, b) for _ in range(5) for a, b in zip(grads(), first))


def test_reversible_and_evaluation_unchanged():
    net = nn.Sequential(block(2), block(2, c=(7, 5))).to(DEV)
    keys, x = list(net.state_dict()), torch.randn(2, 5, 16, 16, device=DEV)
    y = net.eval()(x)
    ndtorch.fuse(net)
    assert [type(m) for m in net] == [fused.FusedBlock] * 2
    assert torch.equal(net(x), y) and list(net.state_dict()) == keys
    ndtorch.fuse(net, undo=True)
    assert [type(m) for m in net] == [nn.Sequential] * 2


def test_other_blocks_are_left_alone():
    others = nn.Sequential(block(2, padding_mode="zeros"), block(2, padding=0), nn.Sequential(*block(2), nn.ReLU()))
    assert not any(type(m) is fused.FusedBlock for m in ndtorch.fuse(others).modules())


def test_padding_wider_than_the_image_raises_like_pytorch():
    with pytest.raises(RuntimeError):
        ndtorch.fuse(nn.Sequential(block(2, k=9))).to(DEV)(torch.randn(2, 5, 4, 16, device=DEV))


def test_compiled_training_matches():
    net = ndtorch.fuse(ndtorch.convert(nn.Sequential(block(2, bias=False)))).to(DEV)
    x = torch.randn(2, 5, 16, 16, device=DEV)
    out, compiled = net(x), torch.compile(net)(x)
    params = list(net.parameters())
    pairs = zip(torch.autograd.grad(compiled.square().sum(), params), torch.autograd.grad(out.square().sum(), params))
    assert close(compiled, out) and all(close(a, b, 1e-4) for a, b in pairs)
