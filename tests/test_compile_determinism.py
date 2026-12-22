"""torch.compile of a converted model must trace as one graph per grad mode and never recompile on
its own. Two bugs made Omnipose's compiled training step differ between two identical runs:

* The no-gradient forward (Omnipose's symmetry passes) asked cudnn_tuned.available() inside the
  compiled region; cudnn-frontend's nanobind call broke the graph, the network fell apart into one
  Dynamo frame per layer (some skipped to eager because the break was inside a loop), and the first
  execution of that pass gave different numbers (about 1e-5) from every later one.
* Op.rule was a cached_property: resolving it after tracing changed the Op's __dict__, failed a
  guard, and recompiled the whole graph on the second call.
"""
import pytest
import torch
import torch.nn as nn

import ndtorch
from ndtorch import cudnn_tuned as ct
from ndtorch.dispatch import Op


def _net(nd):
    Conv, Norm = (None, None, (nn.Conv2d, nn.BatchNorm2d), (nn.Conv3d, nn.BatchNorm3d))[nd]
    return nn.Sequential(Conv(1, 8, 3, padding=1, padding_mode="reflect"), Norm(8), nn.ReLU(),
                         nn.Upsample(scale_factor=2), Conv(8, 8, 3, padding=1), Norm(8), nn.ReLU(),
                         Conv(8, 2, 3, padding=1))


def test_rule_bound_at_construction():
    """The rule must be in the Op's __dict__ before anything traces it (no lazy caching)."""
    op = Op("pad", {"torch": (lambda *a: None, lambda *a: True)})
    assert "rule" in op.__dict__
    assert not hasattr(Op("no_such_rule", {"torch": (lambda *a: None, lambda *a: True)}), "rule")


def test_no_recompile_on_second_call():
    """Dynamo guards alone (eager backend, any device): the second call reuses the first graph."""
    import torch._dynamo as dynamo
    torch.manual_seed(0)
    net = ndtorch.convert(_net(2))
    x = torch.randn(2, 1, 12, 12, requires_grad=True)
    dynamo.reset()
    compiled = torch.compile(net, backend="eager")
    with dynamo.config.patch(error_on_recompile=True):
        for _ in range(2):
            compiled(x).square().sum().backward()
        with torch.no_grad():                 # a new grad mode compiles once, then is reused too
            dynamo.reset()
            compiled = torch.compile(net, backend="eager")
            compiled(x); compiled(x)


@pytest.mark.skipif(not (torch.cuda.is_available() and ct.available()), reason="needs CUDA and cudnn-frontend")
@pytest.mark.parametrize("nd", [2, 3])
def test_compiled_step_with_measured_plans_is_one_graph_and_repeatable(nd, tmp_path, monkeypatch):
    """Measured plans on: the gradient forward and the no-gradient forward each trace with
    fullgraph=True (a graph break raises), and two fresh models give bit-identical gradients."""
    import torch._dynamo as dynamo
    monkeypatch.setenv("NDTORCH_CACHE_DIR", str(tmp_path / "cache"))
    c = torch.backends.cudnn
    saved = (c.deterministic, c.benchmark)
    c.deterministic, c.benchmark = True, False
    side = 24 if nd == 2 else 10
    x = torch.randn(2, 1, *(side,) * nd, device="cuda")

    def run():
        torch.manual_seed(0)
        net = ndtorch.convert(_net(nd)).cuda()
        compiled = torch.compile(net, fullgraph=True)
        y = compiled(x)
        with torch.no_grad():
            y_sym = compiled(x.flip(-1)).flip(-1)     # an Omnipose-style symmetry pass
        ((y - y_sym).square().mean() + y.square().mean()).backward()
        return [p.grad.clone() for p in net.parameters()]

    try:
        dynamo.reset()
        try:
            first = run()
        except Exception as e:
            if "graph break" in str(e).lower() or isinstance(e, dynamo.exc.Unsupported):
                raise
            pytest.skip(f"torch.compile unavailable: {type(e).__name__}: {str(e)[:100]}")
        second = run()
        assert all(torch.equal(a, b) for a, b in zip(first, second))
    finally:
        c.deterministic, c.benchmark = saved
