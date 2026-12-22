import itertools

import pytest
import torch
import torch.nn.functional as F

import ndtorch
from ndtorch import conv as cv

MPS = torch.backends.mps.is_available()
GPU = "mps" if MPS else "cuda" if torch.cuda.is_available() else None
needs_mps = pytest.mark.skipif(GPU is None, reason="needs a GPU (Apple or NVIDIA)")
TOL = {torch.float32: 2e-5, torch.float16: 3e-3, torch.bfloat16: 2e-2}
GEOMETRIES = [dict(k=3, p=1, d=1), dict(k=1, p=0, d=1), dict(k=2, p=0, d=1), dict(k=3, p=2, d=2),
              dict(k=5, p=2, d=1), dict(k=3, p=0, d=1)]
SIZES = {1: 33, 2: 13, 3: 9, 4: 6}


def rel(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return ((a - b).abs().max() / b.abs().max()).item()


def make(nd, C, O, k, dtype=torch.float32, device=GPU, batch=2):
    g = torch.Generator().manual_seed(nd * 100 + C + O + k)
    x = torch.randn(batch, C, *(SIZES[nd],) * nd, generator=g)
    w = torch.randn(O, C, *(k,) * nd, generator=g) * 0.2
    return x.to(device, dtype), w.to(device, dtype)


@needs_mps
@pytest.mark.parametrize("nd,geo,dtype", list(itertools.product([1, 2, 3, 4], GEOMETRIES, list(TOL))))
def test_every_candidate_agrees(nd, geo, dtype):
    """Each implementation of each pass is as accurate as PyTorch's own, against float64 on the CPU.

    The tolerance is the usual one for the dtype, or twice PyTorch's own error on this device,
    whichever is larger (cuDNN may pick FFT/Winograd algorithms with ~1e-3 error in fp32)."""
    k, p, d = geo["k"], (geo["p"],) * nd, (geo["d"],) * nd
    x, w = make(nd, 6, 10, k, dtype)
    b = torch.randn(10, device=GPU, dtype=dtype)
    c64 = lambda t: t.detach().cpu().double()
    y = cv.forward_torch(c64(x), c64(w), c64(b), p, d)
    gy = torch.randn(y.shape, dtype=torch.float64).to(GPU, dtype)
    size = tuple(x.shape[2:])
    cases = [(cv.conv_forward, (x, w, b, p, d), y),
             (cv.conv_input_grad, (gy, w, size, p, d), cv.input_grad_torch(c64(gy), c64(w), size, p, d)),
             (cv.conv_weight_grad, (x, gy, (k,) * nd, p, d), cv.weight_grad_torch(c64(x), c64(gy), (k,) * nd, p, d))]
    for op, args, ref in cases:
        torch_err = rel(op.impls["torch"][0](*args), ref)
        tol = max(TOL[dtype], 2 * torch_err)
        for name in op.eligible(*args):
            got = op.impls[name][0](*args)
            assert got.shape == ref.shape, (op.name, name)
            assert rel(got, ref) < tol, (op.name, name, rel(got, ref), torch_err)


@needs_mps
@pytest.mark.parametrize("nd", [1, 2, 3])
def test_autograd_matches_pytorch(nd):
    x, w = make(nd, 5, 7, 3)
    b = torch.randn(7, device=GPU)
    torch_conv = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}[nd]
    grads = []
    for fn in (ndtorch.conv_nd, torch_conv):
        xs, ws, bs = (t.clone().requires_grad_() for t in (x, w, b))
        y = fn(xs, ws, bs, 1, 1)
        (y * torch.linspace(-1, 1, y.numel(), device=GPU).view_as(y)).sum().backward()
        grads.append((y, xs.grad, ws.grad, bs.grad))
    for a, r in zip(*grads):
        assert rel(a, r) < 1e-5


@needs_mps
def test_4d_matches_cpu_and_gradcheck_shape():
    # exact fp32 on CUDA needs TF32 off (cuDNN uses TF32 on Ampere+ by default: ~3e-4 error)
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        _check_4d()
    finally:
        torch.backends.cudnn.allow_tf32 = tf32


def _check_4d():
    x, w = make(4, 3, 4, 3)
    xs, ws = x.clone().requires_grad_(), w.clone().requires_grad_()
    y = ndtorch.conv_nd(xs, ws, None, 1, 1)
    y.square().sum().backward()
    xc, wc = x.cpu().double().requires_grad_(), w.cpu().double().requires_grad_()
    yc = cv.forward_torch(xc, wc, None, 1, 1)
    yc.square().sum().backward()
    assert rel(y, yc) < 1e-5 and rel(xs.grad, xc.grad) < 1e-4 and rel(ws.grad, wc.grad) < 1e-4


def test_cpu_uses_pytorch():
    x, w = make(3, 4, 4, 3, device="cpu")
    assert cv.conv_forward.choose(x, w, None, (1,) * 3, (1,) * 3) == "torch"
    assert torch.allclose(ndtorch.conv_nd(x, w, None, 1, 1), F.conv3d(x, w, None, 1, 1), atol=1e-5)


def test_strided_and_grouped_go_to_pytorch():
    x, w = make(2, 4, 4, 3, device="cpu")
    w2 = w[:, :2].contiguous()
    assert torch.allclose(ndtorch.conv_nd(x, w2, None, 2, 1, 1, 2), F.conv2d(x, w2, None, 2, 1, 1, 2))


def test_nested_dispatch_does_not_deadlock():
    """A candidate that calls another dispatched op while being timed (blur -> pad)."""
    from ndtorch import filters
    dev = GPU or "cpu"
    x = torch.randn(1, 1, 20, 20, 20, device=dev)
    filters._blur.choose(x, 1.0, 4.0, "reflect")


def test_all_pytorch_plan_is_native_pytorch():
    """With an all-PyTorch plan, conv_nd is PyTorch's convolution: same autograd node."""
    x, w = make(3, 4, 6, 3, device="cpu")
    x.requires_grad_()
    y = ndtorch.conv_nd(x, w, None, 1, 1)
    assert type(y.grad_fn).__name__ == "ConvolutionBackward0"


def test_4d_all_pytorch_plan_is_native_ops():
    x, w = make(4, 3, 4, 3, device="cpu")
    x.requires_grad_()
    y = ndtorch.conv_nd(x, w, None, 1, 1)
    assert "ConvNd" not in type(y.grad_fn).__name__


@needs_mps
def test_plan_selects_own_kernels_on_mps():
    if GPU != "mps":
        pytest.skip("Apple GPU rules")
    x, w = make(3, 32, 32, 3)  # 9^3: the weight gradient runs on Metal on Apple GPUs
    x = torch.randn(2, 32, 32, 32, 32, device=GPU).requires_grad_()
    w = (torch.randn(32, 32, 3, 3, 3, device=GPU) * 0.05).requires_grad_()
    y = ndtorch.conv_nd(x, w, None, 1, 1)
    assert type(y.grad_fn).__name__ == "_ConvNdBackward"
    y.square().sum().backward()
    xr, wr = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    F.conv3d(xr, wr, None, 1, 1).square().sum().backward()
    assert rel(x.grad, xr.grad) < 1e-4 and rel(w.grad, wr.grad) < 1e-4


@pytest.mark.parametrize("nd", [2, 3, 4])
def test_without_a_gradient_no_plan_is_made(nd, monkeypatch):
    """conv_nd skips planning when nothing will be differentiated: it runs the forward of a plan saved earlier, or
    PyTorch's. On CUDA those can be different kernels, equal to rounding."""
    dev = GPU or "cpu"
    x, w = torch.randn(2, 32, *(32,) * nd, device=dev), torch.randn(32, 32, *(3,) * nd, device=dev) * 0.05
    forward = cv.conv_plan(cv.ConvSpec.of(x, w, (1,) * nd, (1,) * nd))[0]
    same = (lambda a, b: rel(a, b) < 1e-5) if forward == "cudnn" else torch.equal
    wg = w.clone().requires_grad_()
    planned = ndtorch.conv_nd(x, wg, None, 1, 1).detach()
    monkeypatch.setattr(cv, "_plan_for", lambda *key: pytest.fail("planned a pass that has no backward"))
    with torch.no_grad():
        assert same(ndtorch.conv_nd(x, wg, None, 1, 1), planned)
    assert same(ndtorch.conv_nd(x, w, None, 1, 1), planned)


@pytest.mark.parametrize("device", ["cpu"] + ([GPU] if GPU else []))
def test_autocast_dtype(device):
    dt = torch.bfloat16
    x = torch.randn(2, 8, 16, 16, 16, device=device)
    w = torch.randn(8, 8, 3, 3, 3, device=device)
    with torch.autocast(device, dtype=dt):
        y = ndtorch.conv_nd(x, w, None, 1, 1)
        y_ref = F.conv3d(x, w, None, 1, 1)
    assert y.dtype == y_ref.dtype


@pytest.fixture
def own(monkeypatch):
    """An implementation that counts as ndtorch's own (its name does not start with "torch"), on any device."""
    from ndtorch.dispatch import always
    monkeypatch.setitem(cv.conv_forward.impls, "own", (cv.forward_torch, always))
    monkeypatch.setitem(cv.conv_weight_grad.impls, "own", (cv.weight_grad_torch, always))
    return "own"


def test_force_reaches_conv_nd(own):
    from ndtorch.dispatch import force
    x, w = make(2, 4, 4, 3, device="cpu")
    x.requires_grad_()
    with force("conv_weight_grad", own):
        y = ndtorch.conv_nd(x, w.requires_grad_(), None, 1, 1)
    assert type(y.grad_fn).__name__ == "_ConvNdBackward"


def test_double_backward_through_own_kernels_raises(own):
    """A ndtorch backward kernel records no graph: create_graph=True must fail loudly, not drop the term."""
    from ndtorch.dispatch import force
    x, w = make(2, 4, 4, 3, device="cpu")
    x.requires_grad_(); w.requires_grad_()
    with force("conv_weight_grad", own):
        y = ndtorch.conv_nd(x, w, None, 1, 1)
    (gx,) = torch.autograd.grad(y.square().sum(), x, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        gx.sum().backward()


def test_double_backward_with_pytorch_backward_passes(own):
    """Own forward, PyTorch backward passes: the backward is PyTorch ops, so second derivatives still match."""
    from ndtorch.dispatch import force
    x, w = make(2, 4, 4, 3, device="cpu")
    x.requires_grad_(); w.requires_grad_()
    with force("conv_forward", own):
        y = ndtorch.conv_nd(x, w, None, 1, 1)
    assert type(y.grad_fn).__name__ == "_ConvNdBackward"
    (gx,) = torch.autograd.grad(y.square().sum(), x, create_graph=True)
    (gw2,) = torch.autograd.grad(gx.square().sum(), w)
    xr, wr = x.detach().double().requires_grad_(), w.detach().double().requires_grad_()
    (gxr,) = torch.autograd.grad(F.conv2d(xr, wr, None, 1, 1).square().sum(), xr, create_graph=True)
    (gw2r,) = torch.autograd.grad(gxr.square().sum(), wr)
    assert rel(gw2, gw2r) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA settings")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_cuda_candidates_under_omnipose_settings(dtype):
    """With Omnipose's cuDNN settings (deterministic, TF32 off) every eligible implementation,
    the flipped-forward input gradient and Triton weight gradient included, matches float64."""
    b = torch.backends
    saved = (b.cudnn.deterministic, b.cudnn.benchmark, b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32)
    b.cudnn.deterministic, b.cudnn.benchmark, b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32 = True, False, False, False
    try:
        for geo in (dict(k=3, p=1, d=1), dict(k=3, p=0, d=1)):
            test_every_candidate_agrees(3, geo, dtype)
        g = torch.randn(2, 10, 9, 9, 9, device="cuda", dtype=dtype)
        w = torch.randn(10, 6, 3, 3, 3, device="cuda", dtype=dtype)
        assert "torch_flipped" in cv.conv_input_grad.eligible(g, w, (9, 9, 9), (1, 1, 1), (1, 1, 1))
    finally:
        b.cudnn.deterministic, b.cudnn.benchmark, b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32 = saved


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cudnn_disabled_keeps_every_pass_on_pytorch():
    """Omnipose's --deterministic turns cuDNN off; no cuDNN-based trick may be planned then."""
    from ndtorch import conv as C
    shapes = [(4, 32, 32, 64, 64, 64), (4, 64, 64, 32, 32, 32), (8, 32, 32, 224, 224)]
    enabled = torch.backends.cudnn.enabled
    try:
        torch.backends.cudnn.enabled = False
        for dtype in (torch.float32, torch.float16):
            for batch, c_in, c_out, *size in shapes:
                spec = C.ConvSpec("cuda", torch.cuda.get_device_capability(0), dtype, batch, c_in, c_out, tuple(size),
                                  (3,) * len(size), (1,) * len(size), (1,) * len(size), C._cudnn_flags())
                assert C.conv_plan(spec) == C.TORCH_PLAN
    finally:
        torch.backends.cudnn.enabled = enabled


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("nd,k", [(3, 3), (3, 1), (4, 3)])
def test_macs_without_tensor_ops_use_pytorch(nd, k, monkeypatch):
    """Older macOS versions and virtual machines cannot build the tensor-operation kernels."""
    from ndtorch import _metal
    monkeypatch.setattr(_metal, "tensor_ops", lambda: False)
    monkeypatch.setattr(_metal, "library", lambda name: pytest.fail(f"built {name}"))
    cv.conv_plan.cache_clear()
    try:
        x, w = (t.requires_grad_() for t in make(nd, 6, 10, k))
        y = ndtorch.conv_nd(x, w, None, 1, k // 2)
        g = torch.randn_like(y)
        dx, dw = torch.autograd.grad(y, (x, w), g)
        c = lambda t: t.detach().cpu().double()
        size, p, d = x.shape[2:], (k // 2,) * nd, (1,) * nd
        assert rel(dx, cv.input_grad_torch(c(g), c(w), size, p, d)) < 1e-4
        assert rel(dw, cv.weight_grad_torch(c(x), c(g), (k,) * nd, p, d)) < 1e-4
    finally:
        cv.conv_plan.cache_clear()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="PyTorch's slow case is on Macs")
def test_channels_last_training_on_macs_uses_plain_order():
    """PyTorch's weight gradient is tens of times slower on channels-last tensors there."""
    x = torch.randn(2, 4, 12, 13, device="mps", requires_grad=True)
    w = torch.randn(6, 4, 3, 3, device="mps", requires_grad=True)
    want = torch.autograd.grad(ndtorch.conv_nd(x, w, padding=1).square().sum(), (x, w))
    xl = x.detach().to(memory_format=torch.channels_last).requires_grad_()
    wl = w.detach().to(memory_format=torch.channels_last).requires_grad_()
    y = ndtorch.conv_nd(xl, wl, padding=1)
    assert y.is_contiguous()
    for a, b in zip(torch.autograd.grad(y.square().sum(), (xl, wl)), want):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-5)
