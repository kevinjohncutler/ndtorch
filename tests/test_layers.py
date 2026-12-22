import itertools

import pytest
import torch
import torch.nn.functional as F

from ndtorch import layers as L

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def candidates_agree(op, args, grad_wrt=0):
    """Every eligible candidate of `op` gives the reference's output and input gradient."""
    results = {}
    for name in op.eligible(*args):
        a = list(args)
        a[grad_wrt] = a[grad_wrt].detach().clone().requires_grad_()
        y = op.impls[name][0](*a)
        y.backward(torch.linspace(-1, 1, y.numel(), device=y.device).view_as(y))
        results[name] = (y.detach().cpu(), a[grad_wrt].grad.cpu())
    ref = results[op.reference]
    for name, (y, g) in results.items():
        assert torch.allclose(y, ref[0], atol=1e-6), (op.name, name)
        assert torch.allclose(g, ref[1], atol=1e-6), (op.name, name)
    return ref


@pytest.mark.parametrize("device,nd,mode", list(itertools.product(DEVICES, [1, 2, 3, 4],
                                                                  ["constant", "reflect", "replicate", "circular"])))
def test_pad(device, nd, mode):
    x = torch.randn(2, 3, *(5,) * nd, device=device)
    pads = tuple((1, 2) for _ in range(nd))
    y, _ = candidates_agree(L._pad, (x, pads, mode))
    if nd <= 3:  # also against PyTorch directly
        assert torch.equal(y, F.pad(x, [v for b, a in reversed(pads) for v in (b, a)], mode=mode).cpu())


@pytest.mark.parametrize("device,nd", list(itertools.product(DEVICES, [1, 2, 3, 4])))
def test_max_pool(device, nd):
    x = torch.randn(2, 3, *(7,) * nd, device=device)  # odd size: remainder dropped, like PyTorch
    y, _ = candidates_agree(L._max_pool, (x, (2,) * nd))
    assert y.shape == (2, 3, *(3,) * nd)


@pytest.mark.parametrize("device,nd", list(itertools.product(DEVICES, [1, 2, 3, 4])))
def test_upsample(device, nd):
    x = torch.randn(2, 3, *(4,) * nd, device=device)
    y, _ = candidates_agree(L._upsample, (x, (2,) * nd))
    assert y.shape == (2, 3, *(8,) * nd)


@pytest.mark.parametrize("device", DEVICES)
def test_modules_4d(device):
    x = torch.randn(2, 4, 4, 6, 6, 6, device=device)
    conv = L.ConvNd(4, 8, 3, dim=4, padding=1, padding_mode="reflect").to(device)
    bn = L.BatchNormNd(8).to(device)
    y = L.UpsampleNearestNd()(L.MaxPoolNd()(bn(conv(x))))
    assert y.shape == (2, 8, 4, 6, 6, 6)
    y.sum().backward()
    assert conv.weight.grad is not None and torch.isfinite(conv.weight.grad).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("impl", ["torch", "stable", "metal"])
@pytest.mark.parametrize("shape", [(2, 4, 6, 7, 5), (3, 2, 9, 4), (2, 3, 4, 5, 6, 3), (2, 5, 70, 300)])
def test_batch_norm_matches_float64(device, impl, shape):
    from ndtorch.dispatch import force
    import torch.nn as nn
    x = torch.randn(shape) * 3 + 1
    g = torch.randn(shape)
    ref = nn.BatchNorm1d(shape[1]).double().train()  # F.batch_norm is rank-agnostic
    xr = x.double().requires_grad_()
    ref(xr.reshape(shape[0], shape[1], -1)).reshape(shape).backward(g.double())
    bn = L.BatchNormNd(shape[1]).to(device).train()
    xi = x.to(device).requires_grad_()
    if impl not in L._batch_norm.eligible(xi, bn):
        pytest.skip(f"{impl} not available on {device}")
    with force("batch_norm", impl):
        bn(xi).backward(g.to(device))
    for a, b in [(xi.grad, xr.grad), (bn.weight.grad, ref.weight.grad), (bn.bias.grad, ref.bias.grad),
                 (bn.running_mean, ref.running_mean), (bn.running_var, ref.running_var)]:
        # sums of 42000 fp32 terms that mostly cancel: the error scales with the largest entry
        assert torch.allclose(a.cpu().double(), b, rtol=1e-4, atol=1e-5 * max(1.0, b.abs().max().item()))


@pytest.mark.skipif("mps" not in DEVICES, reason="needs an Apple GPU")
def test_batch_norm_large_volume_repeatable():
    """Regression: MPS variance reductions are intermittently wrong at this size on some Macs."""
    x = torch.randn(2, 32, 96, 96, 96) * 2 + 1
    ref = torch.nn.functional.batch_norm(x.double(), None, None, training=True)
    bn = L.BatchNormNd(32, affine=False, track_running_stats=False).to("mps").train()
    for _ in range(6):
        got = bn(x.to("mps")).cpu().double()
        assert ((got - ref).norm() / ref.norm()).item() < 1e-5


# ------------------------------------------------------------------------------------------
# Bit-reproducible padding backward
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["reflect", "replicate", "circular"])
@pytest.mark.parametrize("nd", [1, 2, 3, 4])
def test_ordered_pad_matches_reference(device, mode, nd):
    for pads in ([(1, 1)] * nd, [(2, 0)] + [(1, 2)] * (nd - 1), [(4, 4)] * nd, [(0, 0)] * nd):
        pads = tuple(map(tuple, pads))
        x = torch.randn(2, 3, *(5,) * nd)
        w = torch.randn(2, 3, *[5 + a + b for a, b in pads])
        xr = x.double().requires_grad_()
        ref = torch.autograd.grad((L._pad_generic(xr, pads, mode) * w.double()).sum(), xr)[0]
        xi = x.to(device).requires_grad_()
        y = L._pad_ordered(xi, pads, mode)
        assert torch.equal(y.cpu(), L._pad_generic(x, pads, mode))
        grads = [torch.autograd.grad(y, xi, w.to(device), retain_graph=True)[0] for _ in range(4)]
        assert torch.allclose(grads[0].cpu().double(), ref, rtol=1e-5, atol=1e-5 * max(1.0, ref.abs().max().item()))
        assert all(torch.equal(grads[0], g) for g in grads[1:])


@pytest.mark.parametrize("mode", ["reflect", "replicate", "circular"])
@pytest.mark.parametrize("nd", [1, 2, 3, 4])
def test_sliced_pad_adjoint_matches_the_table_one(mode, nd):
    """torch.compile traces the sliced form; eager runs use the index tables."""
    for pads in ([(1, 1)] * nd, [(2, 0)] + [(1, 2)] * (nd - 1), [(4, 4)] * nd, [(0, 0)] * nd):
        pads = tuple(map(tuple, pads))
        g = torch.randn(2, 3, *[5 + a + b for a, b in pads], dtype=torch.float64)
        assert torch.allclose(L._pad_adjoint_sliced(g, pads, mode), L._pad_adjoint(g, pads, mode), atol=1e-12)


def test_ordered_pad_double_backward():
    x = torch.randn(1, 2, 5, 5, dtype=torch.float64, requires_grad=True)
    for mode in ("reflect", "replicate", "circular"):
        fn = lambda v: L._pad_ordered(v, ((1, 2), (2, 1)), mode) ** 2
        assert torch.autograd.gradcheck(fn, x) and torch.autograd.gradgradcheck(fn, x)


@pytest.mark.skipif("cuda" not in DEVICES, reason="the rule applies on CUDA")
def test_reflect_pad_backward_is_reproducible_when_asked():
    """Reflect-padded convolution under Omnipose's cuDNN settings: gradients repeat bit for bit."""
    from ndtorch import rules
    flags = torch.backends.cudnn.deterministic
    try:
        torch.backends.cudnn.deterministic = True
        x = torch.randn(2, 8, 20, 20, 20, device="cuda", requires_grad=True)
        assert rules.pad(x, ((1, 1),) * 3, "reflect") == "ordered"
        assert rules.pad(x.detach(), ((1, 1),) * 3, "reflect") == "torch"
        conv = L.Conv3d(8, 8, 3, padding=1, padding_mode="reflect").cuda()
        grads = []
        for _ in range(6):
            (g,) = torch.autograd.grad(conv(x).square().sum(), x)
            grads.append(g)
        assert all(torch.equal(grads[0], g) for g in grads[1:])
        torch.backends.cudnn.deterministic = False
        assert rules.pad(x, ((1, 1),) * 3, "reflect") == "torch" or torch.are_deterministic_algorithms_enabled()
    finally:
        torch.backends.cudnn.deterministic = flags


def _bits(t):
    return t.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


@pytest.mark.skipif(not (torch.cuda.is_available() and L.triton_pad._has_triton()), reason="Triton on CUDA")
@pytest.mark.parametrize("mode", ["reflect", "replicate", "circular"])
@pytest.mark.parametrize("nd", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_triton_channels_last_pad_is_bit_identical(mode, nd, dtype):
    """triton_pad (one kernel per direction) against the torch channels-last and channels-first versions, bitwise."""
    from ndtorch import triton_pad as T
    fmt = torch.channels_last if nd == 2 else torch.channels_last_3d
    for size, pads in (((7,) * nd, ((1, 1),) * nd), ((5, 9, 6)[:nd], ((2, 0), (1, 3), (3, 2))[:nd]),
                       ((4, 5, 3)[:nd], ((4, 4),) * nd)):
        x = torch.randn(2, 13, *size, device="cuda").to(dtype).contiguous(memory_format=fmt)
        g = torch.randn(2, 13, *[s + b + a for s, (b, a) in zip(size, pads)], device="cuda").to(dtype)
        for gg in (g.contiguous(memory_format=fmt), g):
            assert torch.equal(_bits(T.pad_adjoint(gg, pads, mode)), _bits(L._pad_adjoint_cl(gg, pads, mode)))
            assert torch.equal(_bits(T.pad_adjoint(gg, pads, mode)), _bits(L._pad_adjoint(gg.contiguous(), pads, mode)))
        assert torch.equal(_bits(T.pad_forward(x, pads, mode)), _bits(L._pad_forward_cl(x, pads, mode)))
        assert torch.equal(_bits(T.pad_forward(x, pads, mode)), _bits(L._pad_generic(x.contiguous(), pads, mode)))


@pytest.mark.skipif(not (torch.cuda.is_available() and L.triton_pad._has_triton()), reason="Triton on CUDA")
def test_triton_pad_under_cuda_graph_capture():
    x = torch.randn(2, 8, 12, 11, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_()
    w = torch.randn(2, 8, 16, 13, device="cuda")
    step = lambda: (lambda y: (y, torch.autograd.grad(y, x, w)[0]))(L._pad_ordered(x, ((2, 2), (1, 1)), "reflect"))  # noqa: E731
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ref = [step() for _ in range(3)][-1]
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])


# ------------------------------------------------------------------------------------------
# Bit-reproducible nearest-upsampling backward
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("nd", [1, 2, 3, 4])
def test_pooled_upsample_matches_reference(device, nd):
    for f in ((2,) * nd, (3, 2, 1, 2)[:nd]):
        x = torch.randn(2, 3, *(4,) * nd)
        w = torch.randn(2, 3, *[4 * k for k in f])
        xr = x.double().requires_grad_()
        ref = torch.autograd.grad((L._upsample_generic(xr, f) * w.double()).sum(), xr)[0]
        xi = x.to(device).requires_grad_()
        y = L._upsample_pooled(xi, f)
        assert torch.equal(y.cpu(), L._upsample_generic(x, f))
        grads = [torch.autograd.grad(y, xi, w.to(device), retain_graph=True)[0] for _ in range(4)]
        assert torch.allclose(grads[0].cpu().double(), ref, rtol=1e-5, atol=1e-5)
        assert all(torch.equal(grads[0], g) for g in grads[1:])


def test_pooled_upsample_double_backward():
    x = torch.randn(1, 2, 3, 3, 3, dtype=torch.float64, requires_grad=True)
    fn = lambda v: L._upsample_pooled(v, (2, 2, 2)) ** 2
    assert torch.autograd.gradcheck(fn, x) and torch.autograd.gradgradcheck(fn, x)


def test_upsample_module_matches_pytorch():
    import torch.nn as nn
    x = torch.randn(2, 3, 4, 5, 6)
    for kwargs in (dict(scale_factor=2), dict(scale_factor=(1, 2, 3)), dict(scale_factor=1.5), dict(size=(8, 9, 7)),
                   dict(scale_factor=2, mode="trilinear", align_corners=True)):
        assert torch.equal(L.Upsample(**kwargs)(x), nn.Upsample(**kwargs)(x)), kwargs


@pytest.mark.skipif("mps" not in DEVICES, reason="the rule applies on Apple GPUs")
def test_upsample_backward_is_reproducible_on_apple_gpus():
    from ndtorch import rules
    x = torch.randn(2, 16, 16, 16, 16, device="mps", requires_grad=True)
    assert rules.upsample_nearest(x, (2, 2, 2)) == "pooled"
    assert rules.upsample_nearest(x.detach(), (2, 2, 2)) == "torch"
    up, w = L.Upsample(scale_factor=2), torch.randn(2, 16, 32, 32, 32, device="mps")
    grads = [torch.autograd.grad(up(x), x, w)[0] for _ in range(6)]
    assert all(torch.equal(grads[0], g) for g in grads[1:])
