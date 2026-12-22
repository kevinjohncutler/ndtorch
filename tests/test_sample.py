import itertools

import pytest
import torch
import torch.nn.functional as F

from ndtorch import sample as S
from ndtorch.sample import grid_sample_nd

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
CASES = list(itertools.product(DEVICES, [2, 3], ["bilinear", "nearest"], ["zeros", "border", "reflection"], [False, True]))
ALL_DIMS = list(itertools.product(DEVICES, [1, 2, 3, 4], ["bilinear", "nearest"], ["zeros", "border", "reflection"], [False, True]))


def _run(fn, x, grid, *conf):
    xi, gi = x.clone().requires_grad_(), grid.clone().requires_grad_()
    y = fn(xi, gi, *conf)
    y.backward(torch.linspace(-1, 1, y.numel(), device=y.device).view_as(y))
    return y.detach(), xi.grad, gi.grad


@pytest.mark.parametrize("device,nd,mode,padding_mode,align_corners", ALL_DIMS)
def test_every_candidate_agrees(device, nd, mode, padding_mode, align_corners):
    """All implementations (generic, PyTorch up to 3D, Metal on GPU) agree, gradients included."""
    torch.manual_seed(nd + 10)
    x = torch.randn(2, 3, *(6,) * nd, device=device)
    grid = torch.rand(2, *(4,) * nd, nd, device=device) * 2.6 - 1.3
    conf = (mode, padding_mode, align_corners)
    ref = _run(S._grid_sample_generic, x, grid, *conf)
    for name in S._grid_sample.eligible(x, grid, *conf):
        y, dx, dg = _run(S._grid_sample.impls[name][0], x, grid, *conf)
        assert torch.allclose(y, ref[0], atol=1e-5), name
        assert torch.allclose(dx, ref[1], atol=1e-4), name
        if mode == "bilinear":  # the grid gradient jumps at cell faces; allow a few such samples
            bad = ((dg - ref[2]).abs() > 1e-3 * (1 + ref[2].abs())).float().mean().item()
            assert bad < 0.02, (name, bad)


@pytest.mark.parametrize("device,nd,mode,padding_mode,align_corners", CASES)
def test_matches_grid_sample(device, nd, mode, padding_mode, align_corners):
    torch.manual_seed(nd)
    x = torch.randn(2, 3, *(7,) * nd, device=device)
    grid = (torch.rand(2, *(5,) * nd, nd, device=device) * 2.6 - 1.3)  # includes out-of-range samples
    args = (x, grid, mode, padding_mode, align_corners)
    ref = S._grid_sample_torch(*args)
    got = S._grid_sample_generic(*args)
    assert torch.allclose(got, ref, atol=1e-5), (got - ref).abs().max()
    if mode == "bilinear":  # gradients w.r.t. input and grid
        grads = []
        for fn in (S._grid_sample_torch, S._grid_sample_generic):
            xi, gi = x.clone().requires_grad_(), grid.clone().requires_grad_()
            y = fn(xi, gi, mode, padding_mode, align_corners)
            y.backward(torch.linspace(-1, 1, y.numel(), device=device).view_as(y))
            grads.append((xi.grad, gi.grad))
        assert torch.allclose(grads[0][0], grads[1][0], atol=1e-4)
        # the grid gradient is discontinuous at cell faces and clamp edges; compare away from them
        assert torch.allclose(grads[0][1], grads[1][1], atol=1e-3, rtol=1e-3) or \
            ((grads[0][1] - grads[1][1]).abs() > 1e-3).float().mean() < 0.01


def _reference_4d(x, grid, align_corners):
    """Multilinear sampling in 4D by direct summation, zeros padding."""
    B, C, T, Z, Y, X = x.shape
    sizes = (T, Z, Y, X)
    out = torch.zeros(B, C, *grid.shape[1:-1], dtype=torch.float64)
    coords = [S._unnormalize(grid[..., 3 - d].double(), sizes[d], align_corners) for d in range(4)]
    for corner in itertools.product((0, 1), repeat=4):
        w, idx, ok = 1, [], True
        for d, bit in enumerate(corner):
            i = torch.floor(coords[d]) + bit
            w = w * torch.where(torch.tensor(bit == 1), coords[d] - torch.floor(coords[d]), 1 - (coords[d] - torch.floor(coords[d])))
            ok = ok & (i >= 0) & (i < sizes[d])
            idx.append(i.clamp(0, sizes[d] - 1).long())
        for b in range(B):
            vals = x[b].double()[:, idx[0][b], idx[1][b], idx[2][b], idx[3][b]]
            out[b] += vals * (w[b] * ok[b])
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("align_corners", [False, True])
def test_4d_bilinear(device, align_corners):
    torch.manual_seed(4)
    x = torch.randn(2, 3, 4, 5, 6, 7)
    grid = torch.rand(2, 3, 4, 2, 4) * 2.4 - 1.2
    got = grid_sample_nd(x.to(device), grid.to(device), align_corners=align_corners)
    assert torch.allclose(got.cpu().double(), _reference_4d(x, grid, align_corners), atol=1e-5)


def test_identity_grid_reproduces_input_4d():
    x = torch.randn(1, 2, 3, 4, 5, 6)
    axes = [torch.linspace(-1, 1, s) for s in x.shape[2:]]
    mesh = torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1], -1)[None]  # innermost coordinate first
    assert torch.allclose(grid_sample_nd(x, mesh, align_corners=True), x, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("nd", [2, 3, 4])
def test_deterministic_backward_matches_and_repeats(device, nd):
    """The 'deterministic' sampler equals the generic one and its backward is bit-reproducible,
    even with many samples landing on the same voxels."""
    torch.manual_seed(nd)
    x = torch.randn(2, 3, *(8,) * nd, device=device)
    grid = (torch.randn(2, *(6,) * nd, nd, device=device) * 0.2).clamp(-1, 1)   # clustered: heavy collisions
    gout = torch.randn(2, 3, *(6,) * nd, device=device)
    conf = ("bilinear", "border", True)
    runs = []
    for _ in range(4):
        xi, gi = x.clone().requires_grad_(), grid.clone().requires_grad_()
        y = S._grid_sample_deterministic(xi, gi, *conf)
        y.backward(gout)
        runs.append((y.detach(), xi.grad, gi.grad))
    for r in runs[1:]:
        assert all(torch.equal(a, b) for a, b in zip(runs[0], r))
    xi, gi = x.clone().requires_grad_(), grid.clone().requires_grad_()
    y = S._grid_sample_generic(xi, gi, *conf)
    y.backward(gout)
    assert torch.allclose(runs[0][0], y, atol=1e-6) and torch.allclose(runs[0][1], xi.grad, atol=1e-4)


def test_rule_honors_deterministic_flag():
    if not DEVICES[1:]:
        pytest.skip("needs a GPU")
    dev = DEVICES[1]
    x = torch.randn(1, 2, 8, 8, 8, device=dev, requires_grad=True)
    g = torch.zeros(1, 4, 4, 4, 3, device=dev)
    before = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        assert S._grid_sample.choose(x, g, "bilinear", "zeros", False) == "deterministic"
        assert S._grid_sample.choose(x.detach(), g, "bilinear", "zeros", False) == "torch"
        torch.use_deterministic_algorithms(False)
        assert S._grid_sample.choose(x, g, "bilinear", "zeros", False) == "torch"
    finally:
        torch.use_deterministic_algorithms(before, warn_only=True)


# ------------------------------------------------------------------------------------------
# take_nd
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("impl", ["torch", "exact"])
@pytest.mark.parametrize("nd", [1, 2, 3, 4])
def test_take_nd_matches_indexing(device, impl, nd):
    from ndtorch.dispatch import force
    from ndtorch import take_nd
    torch.manual_seed(nd)
    size = (5, 6, 4, 3)[:nd]
    x = torch.randn(2, 3, *size)
    positions = torch.stack([torch.randint(-2, n + 2, (2, 7, 9)) for n in size], 1)        # some out of range
    clamped = [positions[:, k].clamp(0, n - 1) for k, n in enumerate(size)]
    ref = torch.stack([x[b][(slice(None), *[c[b] for c in clamped])] for b in range(2)])
    w = torch.randn_like(ref)
    xr = x.double().requires_grad_()
    ref_grad = torch.autograd.grad((torch.stack([xr[b][(slice(None), *[c[b] for c in clamped])] for b in range(2)]) * w.double()).sum(), xr)[0]
    xi = x.to(device).requires_grad_()
    with force("take", impl):
        y = take_nd(xi, positions.to(device))
        grads = [torch.autograd.grad(y, xi, w.to(device), retain_graph=True)[0] for _ in range(4)]
    assert torch.equal(y.cpu(), ref)
    assert torch.allclose(grads[0].cpu().double(), ref_grad, atol=1e-5)
    if impl == "exact":
        assert all(torch.equal(grads[0], g) for g in grads[1:])


@pytest.mark.parametrize("device", [d for d in DEVICES if d != "cpu"])
def test_take_nd_exact_backward_repeats_under_heavy_collisions(device):
    from ndtorch.dispatch import force
    from ndtorch import take_nd
    torch.manual_seed(0)
    x = torch.randn(2, 3, 24, 24, 24, device=device, requires_grad=True)
    positions = torch.randint(0, 6, (2, 3, 40, 40, 40), device=device)       # 64000 positions onto 216 voxels
    w = torch.randn(2, 3, 40, 40, 40, device=device)
    with force("take", "exact"):
        grads = [torch.autograd.grad(take_nd(x, positions), x, w)[0] for _ in range(5)]
    assert all(torch.equal(grads[0], g) for g in grads[1:])
    xr = x.detach().cpu().double().requires_grad_()
    with force("take", "torch"):
        (ref,) = torch.autograd.grad(take_nd(xr, positions.cpu()), xr, w.cpu().double())
    assert torch.allclose(grads[0].cpu().double(), ref, rtol=1e-4, atol=1e-3)


def test_take_rule():
    """Repeatable backward always on Apple GPUs, on CUDA when repeatable results were asked for."""
    from ndtorch import rules
    flag = torch.backends.cudnn.deterministic
    try:
        for device in DEVICES:
            flat = torch.randn(1, 2, 10, device=device, requires_grad=True)
            index = torch.zeros(1, 4, dtype=torch.long, device=device)
            for asked in (False, True):
                torch.backends.cudnn.deterministic = asked
                asked = asked or torch.are_deterministic_algorithms_enabled()
                want = "exact" if device == "mps" or (device == "cuda" and asked) else "torch"
                assert rules.take(flat, index) == want
                assert rules.take(flat.detach(), index) == "torch"
    finally:
        torch.backends.cudnn.deterministic = flag


NAN_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", NAN_DEVICES)
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_generic_grid_sample_nan_coordinates_match_torch(device, mode):
    """NaN sample coordinates read 0 (PyTorch gives 0 on CUDA and for nearest, but NaN for bilinear on the CPU);
    NaN.long() used to index out of range (a device-side assert on CUDA) and a NaN weight leaked through the mask.
    Elsewhere the result is PyTorch's."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 6, 7, device=device)
    grid = torch.rand(2, 4, 5, 2, device=device) * 2 - 1
    grid[0, 1, 2, 0] = float("nan")
    grid[1, 3, 4, :] = float("nan")
    got = S._grid_sample_generic(x, grid, mode, "zeros", False)
    ref = F.grid_sample(x, grid, mode=mode, padding_mode="zeros", align_corners=False)
    if device == "cuda":
        torch.cuda.synchronize()
    bad = torch.isnan(grid).any(-1)                       # (B, H, W) sample points with a NaN coordinate
    assert torch.isfinite(got).all()
    assert (got.permute(0, 2, 3, 1)[bad] == 0).all()
    assert torch.allclose(got.permute(0, 2, 3, 1)[~bad], ref.permute(0, 2, 3, 1)[~bad], atol=1e-6)


@pytest.mark.parametrize("device", NAN_DEVICES)
def test_take_nd_nan_positions_do_not_index_out_of_range(device):
    from ndtorch import take_nd
    x = torch.randn(2, 3, 5, 6, device=device)
    pos = torch.rand(2, 2, 4, 4, device=device) * 5
    pos[0, 0, 1, 1] = float("nan")
    pos[1, :, 2, 3] = float("nan")
    out = take_nd(x, pos)
    if device == "cuda":
        torch.cuda.synchronize()
    assert out.shape == (2, 3, 4, 4) and torch.isfinite(out).all()
