"""Convolution plans measured on Apple GPUs (ndtorch.metal_tuned), and the kernel for first layers."""
import itertools
import json

import pytest
import torch
import torch.nn.functional as F

import ndtorch
from ndtorch import _metal, _saved, conv, metal_tuned as mt, rules, tune

pytestmark = pytest.mark.skipif(not (_metal.available() and _metal.tensor_ops()), reason="needs an Apple GPU with macOS 26")
P, D = (0, 0, 0), (1, 1, 1)


def forget():
    mt.clear(); conv.conv_plan.cache_clear(); conv._PLANS.clear()


@pytest.fixture(autouse=True)
def private_tables(tmp_path, monkeypatch):
    monkeypatch.setenv("NDTORCH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(mt.TABLE, "shipped_path", str(tmp_path / "shipped.json"))
    forget()
    yield
    forget()


def layer(c_in=2, c_out=8, size=12, k=3, dtype=torch.float32):
    x = torch.randn(2, c_in, *(size,) * 3, device="mps", dtype=dtype)
    w = torch.randn(c_out, c_in, *(k,) * 3, device="mps", dtype=dtype) * 0.1
    return x.requires_grad_(), w.requires_grad_()


def step(x, w):
    y = ndtorch.conv_nd(x, w)
    return (y.detach(), *torch.autograd.grad(y, (x, w), torch.ones_like(y)))


def no_measuring(monkeypatch):
    monkeypatch.setattr(mt, "measure", lambda spec: pytest.fail("measured again"))


def save(x, w, plan):
    _saved.write(mt.TABLE.path(), mt.TABLE.device(0), {mt.problem_key(x.dtype, x.shape, w.shape, P, D): {"plan": plan}})


def test_measured_once_and_found_again(monkeypatch):
    x, w = layer()
    first = step(x, w)
    with open(mt.TABLE.path()) as f:
        ((device, entries),) = json.load(f)["devices"].items()
    ((key, entry),) = entries.items()
    assert device == mt.TABLE.device(0) and key == "fp32 x2x2x12x12x12 w8x2x3x3x3 p0,0,0 d1,1,1"
    assert all(ms <= default for ms, default in zip(entry["ms"], entry["default_ms"]))
    forget()
    no_measuring(monkeypatch)
    assert all(torch.equal(a, b) for a, b in zip(first, step(x, w)))


def test_shipped_choice_is_used_with_other_versions(monkeypatch):
    x, w = layer()
    plan = ["metal", "metal", "metal"]
    key = mt.problem_key(x.dtype, x.shape, w.shape, P, D)
    _saved.write(mt.TABLE.shipped_path, mt.TABLE.gpu(0) + " macOS 1 torch 1", {key: {"plan": plan}})
    no_measuring(monkeypatch)
    assert mt.plan(conv.ConvSpec.of(x, w, P, D)) == tuple(plan)


def test_without_tuning_the_default_runs(monkeypatch):
    monkeypatch.setenv("NDTORCH_TUNE", "0")
    no_measuring(monkeypatch)
    x, w = layer()
    spec = conv.ConvSpec.of(x, w, P, D)
    assert conv.conv_plan(spec) == rules.conv_plan(spec) == ("torch", "torch_flipped", "metal")


def test_out_of_memory_runs_the_default_and_saves_nothing(monkeypatch):
    def full(spec):
        raise RuntimeError("MPS backend out of memory")
    monkeypatch.setattr(mt, "measure", full)
    x, w = layer()
    spec = conv.ConvSpec.of(x, w, P, D)
    assert mt.plan(spec) == rules.conv_plan(spec) and not mt.TABLE.user(0)


def test_a_plan_from_another_version_is_measured_again(monkeypatch):
    x, w = layer()
    save(x, w, ["a_kernel_we_removed", "torch", "metal"])
    assert "a_kernel_we_removed" not in mt.plan(conv.ConvSpec.of(x, w, P, D))


def test_measuring_leaves_the_random_state_alone():
    x, w = layer()
    torch.manual_seed(1)
    want = torch.randn(4, device="mps")
    torch.manual_seed(1)
    mt.measure(conv.ConvSpec.of(x, w, P, D))
    assert torch.equal(torch.randn(4, device="mps"), want)


@pytest.mark.parametrize("amp", [False, True])
def test_same_forward_with_and_without_gradients(amp, monkeypatch):
    """Inference runs the forward the training step runs, once a plan is saved, and never measures."""
    x, w = layer()
    save(x.half() if amp else x, w, ["metal_direct", "torch_flipped", "metal"])
    no_measuring(monkeypatch)
    with torch.autocast("mps", dtype=torch.float16, enabled=amp):
        y = ndtorch.conv_nd(x, w)
        with torch.no_grad():
            assert torch.equal(y, ndtorch.conv_nd(x, w))
            other = x[:, :, 1:]                             # an unknown shape: PyTorch's forward
            assert torch.equal(ndtorch.conv_nd(other, w), F.conv3d(other, w))


def test_measured_while_compiling():
    """A shape first seen by torch.compile is measured during tracing, on real tensors."""
    layers = torch.nn.Sequential(ndtorch.ConvNd(2, 8, 3, 3), torch.nn.ReLU(), ndtorch.ConvNd(8, 4, 3, 3)).to("mps")
    x = torch.randn(2, 2, 12, 12, 12, device="mps")
    compiled = torch.compile(layers)(x)
    assert len(mt.TABLE.user(0)) == 2
    assert torch.allclose(compiled, layers(x), atol=1e-5)


def test_tune_covers_a_training_step(monkeypatch):
    layers = tune.omnipose_layers(3, 1, 16, nbase=(8, 16))
    rows = tune.tune_mac(layers, ["exact"], log=None)
    assert len(rows) == len(layers) and not any(r["saved"] for r in rows)
    no_measuring(monkeypatch)
    assert all(r["saved"] for r in tune.tune_mac(layers, ["exact"], log=None))


@pytest.mark.parametrize("mode", ["zeros", "reflect"])
def test_converted_layer_uses_the_saved_plan_without_gradients(mode, monkeypatch):
    m = ndtorch.convert(torch.nn.Conv3d(2, 8, 3, padding=1, padding_mode=mode)).to("mps")
    x = torch.randn(2, 2, 12, 12, 12, device="mps")
    calls, impl = [], conv.conv_forward.impls["metal_direct"]
    monkeypatch.setitem(conv.conv_forward.impls, "metal_direct", (lambda *a: calls.append(1) or impl[0](*a), *impl[1:]))
    pad, size = (1, 12) if mode == "zeros" else (0, 14)
    key = mt.problem_key(x.dtype, (2, 2, *(size,) * 3), m.weight.shape, (pad,) * 3, D)
    _saved.write(mt.TABLE.path(), mt.TABLE.device(0), {key: {"plan": ["metal_direct", "torch", "metal"]}})
    with torch.no_grad():
        y = m(x)
    assert calls and torch.equal(y, m(x).detach()) and len(calls) == 2


# ------------------------------------------------------------------------------------------
SHAPES = [(2, 1, 5, (7, 8, 10), 1), (1, 2, 9, (9, 9, 11), 0), (2, 4, 16, (6, 7, 9), 1)]     # batch, C, O, size, padding


@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("shape,dtype", list(itertools.product(SHAPES, (torch.float32, torch.float16))))
def test_first_layer_kernel_matches_float64(shape, dtype, with_bias):
    B, C, O, size, p = shape
    g = torch.Generator().manual_seed(C + O)
    x, w = torch.randn(B, C, *size, generator=g), torch.randn(O, C, 3, 3, 3, generator=g) / (27 * C) ** 0.5
    b = torch.randn(O, generator=g) if with_bias else None
    ref = F.conv3d(x.double(), w.double(), None if b is None else b.double(), padding=p)
    args = (x.to("mps", dtype), w.to("mps", dtype), None if b is None else b.to("mps", dtype), (p,) * 3, D)
    assert "metal_direct" in conv.conv_forward.eligible(*args)
    y = conv.forward_direct_metal(*args)
    assert y.shape == ref.shape and y.dtype == dtype
    assert ((y.cpu().double() - ref).abs().max() / ref.abs().max()) < {torch.float32: 1e-5, torch.float16: 2e-3}[dtype]
    assert torch.equal(y, conv.forward_direct_metal(*args))
