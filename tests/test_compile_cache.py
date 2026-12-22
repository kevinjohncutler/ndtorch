"""torch.compile can cache a converted model's trace. PyTorch's cache skips any graph that holds a custom autograd
Function, so ndtorch uses registered operators while compiling (_ops.py). They must give the eager gradients, and an
entry written by different ndtorch code must never be reused."""
import pytest
import torch
import torch.nn as nn

import ndtorch
from ndtorch import _ops

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
pytestmark = pytest.mark.skipif(DEV is None or DEV == "cuda" and torch.cuda.get_device_capability() < (7, 0),
                                reason="needs a GPU that torch.compile supports")


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    c = torch.backends.cudnn
    saved, c.deterministic = c.deterministic, True
    yield
    c.deterministic = saved
    torch._dynamo.reset()


def small_net(nd, mode="reflect", bias=True):
    Conv, Norm = {2: (nn.Conv2d, nn.BatchNorm2d), 3: (nn.Conv3d, nn.BatchNorm3d)}[nd]
    torch.manual_seed(0)
    return ndtorch.convert(nn.Sequential(
        Conv(2, 8, 3, padding=1, padding_mode=mode, bias=bias), Norm(8), nn.ReLU(), nn.Upsample(scale_factor=2),
        Conv(8, 4, 3, padding=1, bias=bias), nn.ReLU(), Conv(4, 2, 1, bias=bias))).to(DEV)


def step(net, run, x, amp=False):
    net.zero_grad()
    x = x.clone().requires_grad_()
    with torch.autocast(DEV, dtype=torch.float16, enabled=amp):
        y = run(x)
    y.float().square().mean().backward()
    return [y.detach(), x.grad, *(p.grad.clone() for p in net.parameters())]


def compiled_step(net, x, **kw):
    """One step from a fresh compile, and whether its trace came from the cache."""
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    counters.clear()
    out = step(net, torch.compile(net, fullgraph=True), x, **kw)
    seen = counters["aot_autograd"]
    assert not seen.get("autograd_cache_bypass"), "the graph holds something PyTorch will not cache"
    return out, bool(seen.get("autograd_cache_hit"))


def assert_close(got, want, tol):
    """Against the largest gradient: a bias in front of batch norm has a true gradient of zero, so its own is noise."""
    assert (got[0] - want[0]).abs().max() <= tol * want[0].abs().max()
    scale = max(w.abs().max() for w in want[1:])
    assert all((g - w).abs().max() <= tol * scale for g, w in zip(got[1:], want[1:]))


@pytest.mark.parametrize("nd,mode,bias,amp", [(2, "reflect", True, False), (3, "reflect", True, False),
                                              (3, "replicate", False, False), (3, "circular", True, True)])
def test_compiled_step_is_cached_and_matches_eager(nd, mode, bias, amp):
    net, x = small_net(nd, mode, bias), torch.randn(2, 2, *(10,) * nd, device=DEV)
    eager = step(net, net, x, amp)
    first, hit = compiled_step(net, x, amp=amp)
    assert not hit
    second, hit = compiled_step(net, x, amp=amp)
    assert hit
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert_close(first, eager, 5e-2 if amp else 1e-4)


@pytest.mark.skipif(DEV != "cuda", reason="channels-last plans are for NVIDIA GPUs")
@pytest.mark.parametrize("nd,amp", [(2, True), (3, True), (3, False)])
def test_channels_last(nd, amp):
    """Compiled channels-last convolutions run the measured cuDNN plans, as eager ones do."""
    order = torch.channels_last if nd == 2 else torch.channels_last_3d
    net = small_net(nd).to(memory_format=order)
    x = ndtorch.to_channels_last(torch.randn(2, 2, *(10,) * nd, device=DEV))
    eager = step(net, net, x, amp)
    first, _ = compiled_step(net, x, amp=amp)
    second, hit = compiled_step(net, x, amp=amp)
    assert hit and all(torch.equal(a, b) for a, b in zip(first, second))
    assert_close(first, eager, 5e-2 if amp else 1e-4)


def test_other_versions_of_the_code_do_not_share_entries(monkeypatch):
    net, x = small_net(3), torch.randn(2, 2, 10, 10, 10, device=DEV)
    first, hit = compiled_step(net, x)
    assert not hit
    monkeypatch.setattr(_ops, "CODE", "another version")
    assert not compiled_step(net, x)[1]


def test_frozen_weights_and_inputs():
    """Only the gradients that are wanted are computed."""
    net, x = small_net(3), torch.randn(2, 2, 10, 10, 10, device=DEV)
    for p in net[0].parameters():
        p.requires_grad_(False)
    results = []
    for run in (net, torch.compile(net, fullgraph=True)):
        net.zero_grad()
        y = run(x)
        y.square().mean().backward()
        assert net[0].weight.grad is None
        results.append([y.detach(), *(p.grad.clone() for p in net.parameters() if p.requires_grad)])
    assert_close(results[1], results[0], 1e-4)
