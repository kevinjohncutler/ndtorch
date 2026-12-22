"""Measured cuDNN plans (ndtorch.cudnn_tuned): results match PyTorch's in every pass and mode, the choice
is saved and found again (user cache, shipped table), and the switches work. Needs CUDA and cudnn-frontend."""
import json
import math

import pytest
import torch
import torch.nn.functional as F

from ndtorch import _saved, conv, cudnn_tuned as ct, tune

pytestmark = pytest.mark.skipif(not ct.available(), reason="needs CUDA and cudnn-frontend")

TOL = {"exact": 2e-5, "tf32": 5e-3, "fp16": 5e-3}


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("NDTORCH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(ct.TABLE, "shipped_path", str(tmp_path / "shipped.json"))
    c = torch.backends.cudnn
    saved = (c.deterministic, c.benchmark, c.allow_tf32)
    c.deterministic, c.benchmark = True, False
    ct.clear(); conv.conv_plan.cache_clear(); conv._PLANS.clear()
    yield
    c.deterministic, c.benchmark, c.allow_tf32 = saved
    ct.clear(); conv.conv_plan.cache_clear(); conv._PLANS.clear()


def _rel(u, v):
    return ((u.double() - v.double()).norm() / v.double().norm()).item()


@pytest.mark.parametrize("mode", ["exact", "tf32", "fp16"])
@pytest.mark.parametrize("shape", [(2, 8, 16, (20, 18), 3, 0), (2, 4, 8, (10, 9, 8), 3, 0),
                                   (2, 16, 8, (12, 12), 1, 0), (1, 3, 5, (9, 7, 6), 3, 1)])
def test_passes_match_fp64(mode, shape):
    """conv_nd's forward, input and weight gradients through measured plans vs float64 PyTorch."""
    torch.backends.cudnn.allow_tf32 = mode == "tf32"
    dtype = torch.float16 if mode == "fp16" else torch.float32
    b, ci, co, size, k, p = shape
    nd = len(size)
    torch.manual_seed(0)
    x = torch.randn(b, ci, *size, device="cuda", dtype=torch.float64)
    w = torch.randn(co, ci, *(k,) * nd, device="cuda", dtype=torch.float64) / math.sqrt(ci * k ** nd)
    bias = torch.randn(co, device="cuda", dtype=torch.float64)
    ref_conv = F.conv2d if nd == 2 else F.conv3d
    x64, w64, b64 = (t.clone().requires_grad_() for t in (x, w, bias))
    y64 = ref_conv(x64, w64, b64, padding=p)
    gy = torch.randn_like(y64)
    y64.backward(gy)
    xs, ws, bs = (t.to(dtype).requires_grad_() for t in (x, w, bias))
    assert conv.conv_plan(conv.ConvSpec.of(xs, ws, (p,) * nd, (1,) * nd)) == conv.CUDNN_PLAN
    y = conv.conv_nd(xs, ws, bs, padding=p)
    y.backward(gy.to(dtype))
    for got, ref in ((y, y64), (xs.grad, x64.grad), (ws.grad, w64.grad), (bs.grad, b64.grad)):
        assert got.dtype == dtype and got.shape == ref.shape
        assert _rel(got, ref) < TOL[mode]


def test_saved_and_found_again():
    """A measured choice goes to the user cache and is used after the process forgets it."""
    x = torch.randn(2, 8, 18, 18, device="cuda", requires_grad=True)
    w = torch.randn(8, 8, 3, 3, device="cuda", requires_grad=True)
    torch.backends.cudnn.allow_tf32 = False
    y1 = conv.conv_nd(x, w)
    y1.sum().backward()
    with open(ct.TABLE.path()) as f:
        saved = json.load(f)["devices"]
    (device_key, entries), = saved.items()
    assert device_key == ct.TABLE.device(0)
    assert {k.split()[0] for k in entries} == {"forward", "input_grad", "weight_grad"}
    for e in entries.values():
        assert e["ms"] <= e["baseline_ms"] and (e["plan"] is None or {"engine", "knobs", "name"} <= set(e["plan"])
                                                 or set(e["plan"]) == {"triton"})
    ct.clear()
    measured = []
    orig = ct.measure
    ct.measure = lambda *a, **k: measured.append(a) or orig(*a, **k)
    try:
        y2 = conv.conv_nd(x, w)
    finally:
        ct.measure = orig
    assert not measured and torch.equal(y1, y2)


def test_shipped_table_used_without_measuring(tmp_path, monkeypatch):
    """Entries in the shipped table for this GPU model are used as they are, even for another cuDNN version."""
    torch.backends.cudnn.allow_tf32 = False
    layers = tune.omnipose_layers(2, 2, 16, nbase=(8, 16))
    tune.tune_layers(layers, ["exact"], log=None)
    with open(ct.TABLE.path()) as f:
        entries = json.load(f)["devices"][ct.TABLE.device(0)]
    other_version = ct.TABLE.gpu(0) + " cudnn 1"
    with open(ct.TABLE.shipped_path, "w") as f:
        json.dump({"version": 1, "devices": {other_version: entries}}, f)
    monkeypatch.setenv("NDTORCH_CACHE_DIR", str(tmp_path / "empty"))
    monkeypatch.setenv("NDTORCH_TUNE", "0")
    ct.clear()
    rows = tune.tune_layers(layers, ["exact"], log=None)
    assert all(r["saved"] for r in rows)


def test_no_tune_runs_baseline(monkeypatch):
    monkeypatch.setenv("NDTORCH_TUNE", "0")
    x = torch.randn(2, 4, 12, 12, device="cuda", requires_grad=True)
    w = torch.randn(4, 4, 3, 3, device="cuda", requires_grad=True)
    y = conv.conv_nd(x, w)
    y.sum().backward()
    assert torch.allclose(y, F.conv2d(x, w), rtol=1e-4, atol=1e-5)
    assert not any(r for r in ct._RUNNERS.values())


def test_disabled_uses_fixed_choices():
    spec = conv.ConvSpec.of(torch.empty(2, 4, 12, 12, device="cuda"), torch.empty(4, 4, 3, 3, device="cuda"),
                            (0, 0), (1, 1))
    assert conv.conv_plan(spec) == conv.CUDNN_PLAN
    with ct.disabled():
        spec_off = conv.ConvSpec.of(torch.empty(2, 4, 12, 12, device="cuda"), torch.empty(4, 4, 3, 3, device="cuda"),
                                    (0, 0), (1, 1))
        assert "cudnn" not in conv.conv_plan(spec_off)


def test_repeatable():
    """Deterministic plans only: the same step twice gives identical gradients."""
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    x = torch.randn(4, 16, 34, 34, 34, device="cuda")
    w = torch.randn(16, 16, 3, 3, 3, device="cuda")
    out = []
    for _ in range(2):
        xs, ws = x.clone().requires_grad_(), w.clone().requires_grad_()
        conv.conv_nd(xs, ws).square().sum().backward()
        out.append((xs.grad, ws.grad))
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])


def test_omnipose_layers_match_recorded():
    """The preset reproduces the 20 convolutions recorded from Omnipose's 2D training step."""
    layers = tune.omnipose_layers(2, 8, 224)
    assert len(layers) == 20
    shapes = {(x[1], w[0], x[2], w[2]) for x, w, _ in layers}
    assert (1, 32, 226, 3) in shapes and (32, 4, 224, 1) in shapes and (256, 256, 30, 3) in shapes
    assert (256, 256, 28, 1) in shapes and (64, 32, 226, 3) in shapes


def test_no_gradient_forward_uses_known_plan_and_never_measures():
    """A no-gradient forward of a shape measured by a gradient forward runs the same plan (bit-identical);
    a new shape without gradient runs PyTorch's forward and measures nothing."""
    torch.backends.cudnn.allow_tf32 = False
    x = torch.randn(2, 8, 18, 18, 18, device="cuda")
    w = torch.randn(8, 8, 3, 3, 3, device="cuda", requires_grad=True)
    y_grad = conv.conv_nd(x, w).detach()
    measured = []
    orig = ct.measure
    ct.measure = lambda *a, **k: measured.append(a) or orig(*a, **k)
    try:
        with torch.no_grad():
            assert torch.equal(conv.conv_nd(x, w), y_grad)
            x2 = torch.randn(2, 8, 22, 20, 18, device="cuda")
            assert torch.allclose(conv.conv_nd(x2, w), F.conv3d(x2, w), rtol=1e-4, atol=1e-4)
    finally:
        ct.measure = orig
    assert not measured


def test_stale_entry_for_no_gradient_forward_does_not_skip_measuring():
    """A no-gradient forward may run a stale saved choice, but a later gradient forward still measures."""
    torch.backends.cudnn.allow_tf32 = False
    x = torch.randn(2, 8, 12, 12, 12, device="cuda")
    w = torch.randn(8, 8, 3, 3, 3, device="cuda")
    key = ct.problem_key("forward", "exact", True, x.shape, w.shape, (0,) * 3, (1,) * 3)
    g, *_ = ct._graph(0, "forward", torch.float32, "exact", True, x.shape, w.shape, (0,) * 3, (1,) * 3)
    stale = {"plan": ct._plan_config(g, 0), "ms": 1.0, "baseline_ms": 1.0, "kernels": 0}   # older candidate set
    _saved.write(ct.TABLE.path(), ct.TABLE.device(0), {key: stale})
    with torch.no_grad():
        assert ct.forward_if_known(x, w, None, (0,) * 3, (1,) * 3) is not None
    assert not ct._RUNNERS and not ct._CALL
    measured = []
    orig = ct.measure
    ct.measure = lambda *a, **k: measured.append(a[1]) or orig(*a, **k)
    try:
        ct.forward(x, w, None, (0,) * 3, (1,) * 3)
    finally:
        ct.measure = orig
    assert measured == ["forward"]


def test_runners_share_one_workspace_per_stream():
    torch.backends.cudnn.allow_tf32 = False
    for size in (10, 12):
        x = torch.randn(2, 8, size, size, size, device="cuda", requires_grad=True)
        w = torch.randn(8, 8, 3, 3, 3, device="cuda", requires_grad=True)
        conv.conv_nd(x, w).sum().backward()
    assert len(ct._WORKSPACE) <= 1
    ct.clear()
    assert not ct._WORKSPACE
