import itertools

import pytest
import torch
import torch.nn.functional as F

from ndtorch import filters as Fl
from ndtorch import geometry as G
from ndtorch.sample import grid_sample_nd

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("device,nd,sigma", list(itertools.product(DEVICES, [1, 2, 3, 4], [0.7, 1.5])))
def test_blur_candidates_agree(device, nd, sigma):
    x = torch.randn(2, 3, *(9,) * nd, device=device)
    args = (x, sigma, 4.0, "reflect")
    ref = Fl._blur_separable(*args)
    for name in Fl._blur.eligible(*args):
        assert torch.allclose(Fl._blur.impls[name][0](*args), ref, atol=1e-5), name
    if nd == 3:  # same as scipy-style dense convolution of a delta far from the border
        d = torch.zeros(1, 1, 15, 15, 15, device=device); d[..., 7, 7, 7] = 1
        k1 = Fl._gaussian_1d(sigma, 4.0, device, torch.float32)
        r = (k1.numel() - 1) // 2
        dense = (k1.view(-1, 1, 1) * k1.view(1, -1, 1) * k1.view(1, 1, -1))
        assert torch.allclose(Fl.gaussian_blur_nd(d, sigma)[0, 0, 7 - r:8 + r, 7 - r:8 + r, 7 - r:8 + r], dense, atol=1e-6)


@pytest.mark.parametrize("device,nd", list(itertools.product(DEVICES, [1, 2, 3, 4])))
def test_max_filter(device, nd):
    x = torch.randn(2, 2, *(6,) * nd, device=device)
    ref = Fl._max_filter_separable(x, 3)
    for name in Fl._max_filter.eligible(x, 3):
        assert torch.equal(Fl._max_filter.impls[name][0](x, 3), ref), name
    # brute force: max over the 3^nd neighborhood with -inf outside
    pad = F.pad(x, (1, 1) * nd, value=float("-inf"))
    brute = torch.stack([pad[(..., *(slice(o, o + 6) for o in off))]
                         for off in itertools.product(range(3), repeat=nd)]).amax(0)
    assert torch.equal(ref, brute)


@pytest.mark.parametrize("nd", [2, 3, 4, 5])
def test_random_rotation_is_rotation(nd):
    g = torch.Generator().manual_seed(nd)
    for _ in range(5):
        q = G.random_rotation(nd, g, torch.float64)
        assert torch.allclose(q @ q.T, torch.eye(nd, dtype=torch.float64), atol=1e-12)
        assert abs(torch.linalg.det(q).item() - 1) < 1e-12


@pytest.mark.parametrize("nd,align_corners", list(itertools.product([2, 3], [False, True])))
def test_affine_grid_matches_torch(nd, align_corners):
    theta = torch.cat([G.random_rotation(nd), torch.randn(nd, 1) * 0.1], 1)[None].repeat(2, 1, 1)
    size = (2, 1, *range(5, 5 + nd))
    assert torch.allclose(G._affine_grid_generic(theta, size, align_corners),
                          F.affine_grid(theta, list(size), align_corners=align_corners), atol=1e-6)


def test_4d_rotation_matches_analytic():
    """Resampling a smooth 4D function on a rotated grid gives the analytic rotated function."""
    s = 24
    f = lambda c: torch.exp(-((c[..., 0] - 0.1) ** 2 + 2 * (c[..., 1] + 0.05) ** 2 + c[..., 2] ** 2 + (c[..., 3] - 0.1) ** 2) * 2)
    base = G._base_grid((s,) * 4, True, torch.float64, "cpu")[..., :4]      # (t, z, y, x, coord), innermost first
    vol = f(base)[None, None]
    q = G.random_rotation(4, torch.Generator().manual_seed(0), torch.float64)
    grid = G.affine_grid_nd(torch.cat([q, torch.zeros(4, 1, dtype=torch.float64)], 1)[None], vol.shape, align_corners=True)
    got = grid_sample_nd(vol, grid, align_corners=True)
    inner = (0, 0, *(slice(7, 17),) * 4)  # stays inside the volume under any rotation
    assert (got[inner] - f(grid[0])[inner[2:]]).abs().max() < 0.02
