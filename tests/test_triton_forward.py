"""Triton fp32 convolution forward and input gradient (ndtorch.triton_forward): matches float64 PyTorch in
1 to 3 dims with padding, dilation and bias, repeats bit for bit, and the tuner can choose and reuse it."""
import json
import math

import pytest
import torch
import torch.nn.functional as F

from ndtorch import _saved, conv, cudnn_tuned as ct, triton_forward as tf

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and tf._has_triton()), reason="needs CUDA and Triton")

CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
SHAPES = [  # (batch, c_in, c_out, size, kernel, padding, dilation)
    (2, 1, 32, (14, 13, 12), 3, 0, 1), (2, 16, 24, (11, 10, 9), 3, 1, 1), (1, 8, 5, (13, 12, 11), 3, 2, 2),
    (2, 40, 4, (8, 7, 6), 1, 0, 1), (2, 3, 17, (30, 29), 3, 1, 1), (2, 5, 7, (50,), 5, 2, 1)]
TOL = {"ieee": 1e-5, "tf32": 5e-3}


def _rel(u, v):
    return ((u.double() - v.double()).abs().max() / v.double().abs().max()).item()


@pytest.mark.parametrize("precision", ["ieee", "tf32"])
@pytest.mark.parametrize("shape", SHAPES)
def test_forward_and_input_grad_match_fp64(shape, precision):
    b, ci, co, size, k, p, d = shape
    nd = len(size)
    torch.manual_seed(0)
    x = torch.randn(b, ci, *size, device="cuda")
    w = torch.randn(co, ci, *(k,) * nd, device="cuda") / math.sqrt(ci * k ** nd)
    bias = torch.randn(co, device="cuda")
    ref = CONV[nd](x.double(), w.double(), bias.double(), padding=p, dilation=d)
    for cfg in tf.candidates(co):
        y = tf.forward(x, w, bias, p, d, cfg, precision)
        assert y.shape == ref.shape and _rel(y, ref) < TOL[precision], cfg
    g = torch.randn_like(ref).float()
    ref_dx = torch.ops.aten.convolution_backward(g.double(), x.double(), w.double(), None, (1,) * nd, (p,) * nd,
                                                 (d,) * nd, False, (0,) * nd, 1, (True, False, False))[0]
    for cfg in tf.candidates(ci):
        dx = tf.input_grad(g, w, size, p, d, cfg, precision)
        assert dx.shape == ref_dx.shape and _rel(dx, ref_dx) < TOL[precision], cfg


def test_repeatable():
    x = torch.randn(2, 32, 20, 20, 20, device="cuda")
    w = torch.randn(32, 32, 3, 3, 3, device="cuda")
    for cfg in tf.candidates(32):
        assert torch.equal(tf.forward(x, w, None, 0, 1, cfg), tf.forward(x, w, None, 0, 1, cfg))


@pytest.fixture
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("NDTORCH_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(ct.TABLE, "shipped_path", str(tmp_path / "shipped.json"))
    c = torch.backends.cudnn
    saved = (c.deterministic, c.benchmark, c.allow_tf32)
    c.deterministic, c.benchmark, c.allow_tf32 = True, False, False
    ct.clear(); conv.conv_plan.cache_clear(); conv._PLANS.clear()
    yield
    c.deterministic, c.benchmark, c.allow_tf32 = saved
    ct.clear(); conv.conv_plan.cache_clear(); conv._PLANS.clear()


@pytest.mark.skipif(not ct.backends(), reason="needs a measuring backend")
def test_saved_triton_plan_is_used(private_cache):
    """A saved {'triton': config} entry runs the Triton kernel: same bits as calling it directly."""
    x = torch.randn(2, 16, 18, 18, 18, device="cuda", requires_grad=True)
    w = torch.randn(16, 16, 3, 3, 3, device="cuda", requires_grad=True)
    cfg = tf.candidates(16)[0]
    keys = {p: ct.problem_key(p, "exact", True, a, b, (0,) * 3, (1,) * 3) for p, a, b in
            (("forward", x.shape, w.shape), ("input_grad", (2, 16, 16, 16, 16), w.shape))}
    entry = {"plan": {"triton": list(cfg)}, "ms": 1.0, "baseline_ms": 2.0, "kernels": 2}
    _saved.write(ct.TABLE.path(), ct.TABLE.device(0), {k: entry for k in keys.values()})
    measured = []
    orig = ct.measure
    ct.measure = lambda *a, **k: measured.append(a[1]) or orig(*a, **k)
    try:
        y = conv.conv_nd(x, w)
        gy = torch.randn_like(y)
        y.backward(gy)
    finally:
        ct.measure = orig
    assert torch.equal(y.detach(), tf.forward(x.detach(), w.detach(), None, 0, 1, cfg))
    assert torch.equal(x.grad, tf.input_grad(gy, w.detach(), x.shape[2:], 0, 1, cfg))
    assert measured == ["weight_grad"]        # forward and input gradient came from the saved entries


@pytest.mark.skipif(not ct.backends(), reason="needs a measuring backend")
def test_measuring_considers_triton(private_cache):
    """Exact fp32 3D: the measured entry records the Triton configs it timed."""
    x = torch.randn(2, 32, 26, 26, 26, device="cuda", requires_grad=True)
    w = torch.randn(32, 32, 3, 3, 3, device="cuda", requires_grad=True)
    conv.conv_nd(x, w).sum().backward()
    with open(ct.TABLE.path()) as f:
        (entries,) = json.load(f)["devices"].values()
    fwd = next(e for k, e in entries.items() if k.startswith("forward"))
    assert fwd["triton_configs"] == len(tf.candidates(32))


@pytest.mark.skipif(not ct.backends(), reason="needs a measuring backend")
def test_entry_from_older_candidate_set_is_measured_again(private_cache, monkeypatch):
    """A saved forward choice made before Triton was a candidate is measured again; with tuning off it is used."""
    x = torch.randn(2, 8, 12, 12, 12, device="cuda")
    w = torch.randn(8, 8, 3, 3, 3, device="cuda")
    key = ct.problem_key("forward", "exact", True, x.shape, w.shape, (0,) * 3, (1,) * 3)
    _saved.write(ct.TABLE.path(), ct.TABLE.device(0), {key: {"plan": None, "ms": 1.0, "baseline_ms": 1.0}})
    measured = []
    orig = ct.measure
    monkeypatch.setattr(ct, "measure", lambda *a, **k: measured.append(a[1]) or orig(*a, **k))
    monkeypatch.setenv("NDTORCH_TUNE", "0")
    ct.forward(x, w, None, (0,) * 3, (1,) * 3)
    assert measured == []
    ct.clear()
    monkeypatch.setenv("NDTORCH_TUNE", "1")
    ct.forward(x, w, None, (0,) * 3, (1,) * 3)
    assert measured == ["forward"]
    assert ct.lookup(0, key)["kernels"] == ct.kernels("forward", "exact") == 2


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_runs_on_the_tensors_device_not_the_current_one():
    """Inputs on cuda:1 with cuda:0 current: the kernel launches on cuda:1 (forward, input gradient, tuner runner)."""
    prev = torch.cuda.current_device()
    torch.cuda.set_device(0)
    try:
        torch.manual_seed(0)
        x = torch.randn(2, 8, 12, 11, 10, device="cuda:1")
        w = torch.randn(16, 8, 3, 3, 3, device="cuda:1") / math.sqrt(8 * 27)
        bias = torch.randn(16, device="cuda:1")
        ref = F.conv3d(x.double(), w.double(), bias.double(), padding=1)
        y = tf.forward(x, w, bias, 1, 1)
        assert y.device == x.device and _rel(y, ref) < TOL["ieee"]
        g = torch.randn_like(ref).float()
        ref_dx = torch.ops.aten.convolution_backward(g.double(), x.double(), w.double(), None, (1,) * 3, (1,) * 3,
                                                     (1,) * 3, False, (0,) * 3, 1, (True, False, False))[0]
        dx = tf.input_grad(g, w, x.shape[2:], 1, 1)
        assert dx.device == x.device and _rel(dx, ref_dx) < TOL["ieee"]
        runner = ct._TritonRunner("forward", tf.DEFAULT_CONFIG, (1,) * 3, (1,) * 3, tuple(x.shape[2:]), "ieee")
        assert _rel(runner(x, w) + bias.view(1, -1, 1, 1, 1), ref) < TOL["ieee"]
        torch.cuda.synchronize(1)
        assert torch.cuda.current_device() == 0
    finally:
        torch.cuda.set_device(prev)


def test_offsets_fit_bounds_the_output():
    """The int32 position bound covers the output (an input gradient's output is larger than its input)."""
    assert tf.offsets_fit(4, (64, 64, 64), (64, 64, 64))
    assert not tf.offsets_fit(1, (1024, 1024, 1024), (1024, 1024, 2048))
    assert not tf.offsets_fit(1024, (128, 128, 128), (128, 128, 128))
