"""convert() must not change what a model IS (classes, flags, state) and every layer must follow
train/eval mode exactly as PyTorch's does."""
import copy

import pytest
import torch
import torch.nn as nn

import ndtorch
from ndtorch import layers as L

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])


def small_net(dim=3):
    conv, bn = {2: (nn.Conv2d, nn.BatchNorm2d), 3: (nn.Conv3d, nn.BatchNorm3d)}[dim]
    pool = {2: nn.MaxPool2d, 3: nn.MaxPool3d}[dim]
    return nn.Sequential(bn(2, momentum=0.05), nn.ReLU(inplace=True), conv(2, 8, 3, padding=1, padding_mode="reflect"),
                         pool(2), bn(8), nn.ReLU(inplace=True), conv(8, 4, 3, padding=1), nn.Upsample(scale_factor=2))


@pytest.mark.parametrize("start_training", [True, False])
def test_convert_preserves_identity_flags_and_state(start_training):
    net = small_net().train(start_training)
    before = {n: (m, type(m).__mro__[0], m.training) for n, m in net.named_modules()}
    keys = list(net.state_dict())
    ndtorch.convert(net)
    for n, m in net.named_modules():
        assert m is before[n][0]                       # same objects
        assert m.training == before[n][2] == start_training
        assert isinstance(m, before[n][1])             # still an nn.Conv3d / nn.BatchNorm3d ...
    assert list(net.state_dict()) == keys
    assert type(net[2]) is L.Conv3d and type(net[0]) is L.BatchNorm3d and type(net[3]) is nn.MaxPool3d
    ndtorch.convert(net, undo=True)
    assert all(type(m) is before[n][1] for n, m in net.named_modules())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_train_and_eval_modes_match_pytorch(device, dim):
    """Same outputs, gradients and running statistics as the unconverted model through a
    train -> eval -> train sequence, including a no_grad forward in training mode."""
    torch.manual_seed(0)
    ref = small_net(dim).to(device)
    net = ndtorch.convert(copy.deepcopy(ref))
    xs = [torch.randn(3, 2, *(12,) * dim, device=device) for _ in range(4)]

    def close(a, b, tol=2e-4):
        return torch.allclose(a, b, rtol=tol, atol=tol)

    for m in (ref, net):
        m.train()
    ya, yb = ref(xs[0]), net(xs[0])
    assert close(ya, yb)
    ya.square().sum().backward(); yb.square().sum().backward()
    assert all(close(p.grad, q.grad, 2e-3) for p, q in zip(ref.parameters(), net.parameters()))
    with torch.no_grad():                               # training-mode forward without grad still updates stats
        assert close(ref(xs[1]), net(xs[1]))
    for (k, a), b in zip(ref.state_dict().items(), net.state_dict().values()):
        assert close(a.float(), b.float()), k           # running_mean / running_var / num_batches_tracked
    for m in (ref, net):
        m.eval()
    stats = copy.deepcopy(net.state_dict())
    with torch.no_grad():
        assert close(ref(xs[2]), net(xs[2]))
    assert all(torch.equal(stats[k], v) for k, v in net.state_dict().items())   # eval must not touch statistics
    for m in (ref, net):
        m.train()
    assert close(ref(xs[3]), net(xs[3]))
    assert not torch.equal(stats["0.running_mean"], net.state_dict()["0.running_mean"])


@pytest.mark.parametrize("device", DEVICES)
def test_eval_uses_running_statistics_not_batch(device):
    net = ndtorch.convert(small_net().to(device)).eval()
    x = torch.randn(2, 2, 8, 8, 8, device=device)
    with torch.no_grad():
        a = net(x)
        b = net(torch.cat([x, x * 5 + 3]))[:2]          # a different batch must not change the first samples
    assert torch.allclose(a, b, atol=1e-5)
    assert L._batch_norm.choose(x, net[0]) == "torch"


def test_isinstance_based_code_still_sees_layers():
    net = ndtorch.convert(small_net())
    assert sum(isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) for m in net.modules()) == 2
    assert sum(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in net.modules()) == 2
    assert sum(isinstance(m, nn.BatchNorm3d) for m in net.modules()) == 2


@pytest.mark.parametrize("device", [d for d in DEVICES if d != "cpu"])
def test_every_conv_implementation_is_repeatable(device, monkeypatch):
    """Each implementation of each pass returns bit-identical results when called twice, in cuDNN's
    deterministic mode (Omnipose's setting; without it cuDNN may pick nondeterministic algorithms)."""
    from ndtorch import conv as cv
    if device == "cuda":
        monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    torch.manual_seed(0)
    x = torch.randn(2, 32, 20, 20, 20, device=device); w = torch.randn(32, 32, 3, 3, 3, device=device) * 0.05
    gy = torch.randn(2, 32, 20, 20, 20, device=device)
    p, d = (1, 1, 1), (1, 1, 1)
    for op, args in ((cv.conv_forward, (x, w, None, p, d)), (cv.conv_input_grad, (gy, w, (20, 20, 20), p, d)),
                     (cv.conv_weight_grad, (x, gy, (3, 3, 3), p, d))):
        for name in op.eligible(*args):
            a, b = op.impls[name][0](*args), op.impls[name][0](*args)
            assert torch.equal(a, b), (op.name, name)


@pytest.mark.parametrize("device", [d for d in DEVICES if d != "cpu"])
def test_batch_norm_implementations_are_repeatable(device):
    x = torch.randn(4, 16, 24, 24, 24, device=device)
    g = torch.randn_like(x)
    from ndtorch.dispatch import force
    for impl in ("torch", "stable", "metal"):
        outs = []
        for _ in range(2):
            bn = L.BatchNorm3d(16).to(device).train()
            xi = x.clone().requires_grad_()
            if impl not in L._batch_norm.eligible(xi, bn):
                break
            with force("batch_norm", impl):
                y = bn(xi)
            y.backward(g)
            outs.append((y.detach(), xi.grad, bn.weight.grad, bn.running_var.clone()))
        if len(outs) == 2:
            assert all(torch.equal(a, b) for a, b in zip(*outs)), impl


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="compiled-mode check runs on Apple GPUs")
def test_compiled_model_follows_mode_switches():
    """A compiled converted model must switch between batch statistics and running statistics
    when train()/eval() is called, exactly like the eager model."""
    torch.manual_seed(0)
    net = ndtorch.convert(small_net().to("mps"))
    eager = copy.deepcopy(net)
    compiled = torch.compile(net)
    x = torch.randn(2, 2, 12, 12, 12, device="mps")
    for mode in (True, False, True, False):
        compiled.train(mode); eager.train(mode)
        with torch.no_grad():
            a, b = compiled(x), eager(x)
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), f"training={mode}"
    for (k, v), w in zip(net.state_dict().items(), eager.state_dict().values()):
        assert torch.allclose(v.float(), w.float(), atol=1e-5), k


@pytest.mark.parametrize("nd, channels_last", [(3, False), (2, False), (2, True)])
def test_compiled_model_with_reproducible_backward_passes(nd, channels_last):
    """The ordered padding and pooled upsampling backward passes trace with no graph breaks."""
    import torch._dynamo as dynamo
    from ndtorch.dispatch import force
    torch.manual_seed(0)
    Conv, Norm = (None, None, (nn.Conv2d, nn.BatchNorm2d), (nn.Conv3d, nn.BatchNorm3d))[nd]
    net = nn.Sequential(Conv(2, 4, 3, padding=1, padding_mode="reflect"), Norm(4), nn.ReLU(),
                        nn.Upsample(scale_factor=2), Conv(4, 2, 3, padding=1, padding_mode="replicate"))
    ndtorch.convert(net)
    x = torch.randn(2, 2, *(8,) * nd)
    if channels_last:
        net, x = net.to(memory_format=torch.channels_last), x.to(memory_format=torch.channels_last)
    x.requires_grad_()
    with force("pad", "ordered"), force("upsample_nearest", "pooled"):
        ref = torch.autograd.grad(net(x).square().sum(), [x, *net.parameters()])
        dynamo.reset(); dynamo.utils.counters.clear()
        try:
            got = torch.autograd.grad(torch.compile(net)(x).square().sum(), [x, *net.parameters()])
        except Exception as e:  # no compiler toolchain on this machine
            pytest.skip(f"torch.compile unavailable: {type(e).__name__}")
        assert not dynamo.utils.counters["graph_break"]
        scale = max(a.abs().max().item() for a in ref)
        assert max((a - b).abs().max().item() for a, b in zip(ref, got)) < 1e-5 * scale
        again = torch.autograd.grad(net(x).square().sum(), [x, *net.parameters()])
        assert all(torch.equal(a, b) for a, b in zip(ref, again))
