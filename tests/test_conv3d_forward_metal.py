"""conv3d_forward_metal (3x3x3, stride 1) against float64 on the CPU, for every algorithm."""
import itertools

import pytest
import torch
import torch.nn.functional as F

from ndtorch import _metal
from ndtorch import conv as cv

pytestmark = pytest.mark.skipif(not _metal.available(), reason="needs an Apple GPU")
TOL = {torch.float32: 1e-5, torch.float16: 2e-3}
# (batch, C, O, spatial size, padding): odd sizes, 1 and 2 input channels, padding 0 and 1
SHAPES = [(2, 1, 5, (7, 8, 10), 1), (1, 2, 9, (9, 9, 11), 0), (2, 8, 16, (6, 7, 9), 1),
          (1, 16, 24, (9, 10, 11), 0), (1, 32, 40, (7, 9, 8), 1)]
needs_tensor_ops = pytest.mark.skipif(not _metal.tensor_ops(), reason="needs Metal tensor operations (macOS 26)")
ALGORITHMS = ["auto", "direct", "smm", pytest.param("mpp", marks=needs_tensor_ops)]


def rel(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return ((a - b).abs().max() / b.abs().max()).item()


def make(B, C, O, size, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, C, *size, generator=g)
    w = torch.randn(O, C, 3, 3, 3, generator=g) / (27 * C) ** 0.5
    return x, w, torch.randn(O, generator=g)


@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("shape,dtype", list(itertools.product(SHAPES, list(TOL))))
def test_matches_float64(shape, dtype, algorithm, with_bias):
    B, C, O, size, p = shape
    x, w, b = make(B, C, O, size, seed=C + O)
    b = b if with_bias else None
    ref = F.conv3d(x.double(), w.double(), None if b is None else b.double(), padding=p)
    xm, wm, bm = x.to("mps", dtype), w.to("mps", dtype), None if b is None else b.to("mps", dtype)
    y = cv.conv3d_forward_metal(xm, wm, bm, p, algorithm=algorithm)
    assert y.shape == ref.shape and y.dtype == dtype
    torch_err = rel(F.conv3d(xm, wm, bm, padding=p), ref)
    assert rel(y, ref) <= max(TOL[dtype], 2 * torch_err)
    # bit-identical run to run
    assert torch.equal(y, cv.conv3d_forward_metal(xm, wm, bm, p, algorithm=algorithm))


@needs_tensor_ops
def test_weight_cache_follows_in_place_updates():
    x, w, _ = make(1, 32, 32, (6, 6, 6), seed=1)
    xm, wm = x.to("mps"), w.to("mps")
    y0 = cv.conv3d_forward_metal(xm, wm, None, 1, algorithm="mpp")
    with torch.no_grad():
        wm.mul_(2)
    y1 = cv.conv3d_forward_metal(xm, wm, None, 1, algorithm="mpp")
    assert rel(y1, 2 * y0) < 1e-6


def test_channels_last_copy():
    x = torch.randn(2, 37, 5, 6, 7, device="mps")
    assert torch.equal(cv.to_channels_last_metal(x), x.permute(0, 2, 3, 4, 1).contiguous())
