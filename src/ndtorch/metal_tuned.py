"""Measured convolution plans on Apple GPUs: the counterpart of cudnn_tuned.

For each 3D or 4D convolution shape, every pass (forward, input gradient, weight gradient) is timed once with each
implementation that can run it, PyTorch's included, and the fastest is kept. It must beat the default
(rules.conv_plan) by 5% and agree with its result. The choice is saved, so it is made once per Mac and software
version; the tables that ship with the package cover the Macs we measured. 1D and 2D are not measured: there
PyTorch's kernels were fastest, or within noise, for every layer on the M1 Ultra and the M5 Max.

Macs share the GPU with the display and other programs, which adds milliseconds to random calls, sometimes to one
kernel more than another for a second or so. So the candidates take turns, each one's best time counts, and a kernel
replaces the default only if it wins again after the other passes were timed.
"""
from __future__ import annotations

import functools
import platform
import time
from math import prod

import torch

from . import _metal, _platform
from ._saved import Table, tuning_allowed

_DTYPES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
_TOLERANCE = {torch.float32: 1e-4, torch.float16: 2e-2, torch.bfloat16: 1e-1}   # relative to the default's result
_ROUNDS, _MARGIN = 4, 0.95


@functools.cache
def _gpu(index) -> str:
    return f"{_platform.apple_chip()} {_metal.gpu_cores()} cores"


@functools.cache
def _versions(index) -> str:
    return f"macOS {platform.mac_ver()[0]} torch {torch.__version__.split('+')[0]}"


TABLE = Table("metal_plans.json", _gpu, _versions)


def problem_key(dtype, x_shape, w_shape, padding, dilation) -> str:
    """One convolution as text: 'fp32 x4x32x66x66x66 w32x32x3x3x3 p0,0,0 d1,1,1'."""
    return (f"{_DTYPES[dtype]} x{'x'.join(map(str, x_shape))} w{'x'.join(map(str, w_shape))} "
            f"p{','.join(map(str, padding))} d{','.join(map(str, dilation))}")


def key_of(spec) -> str:
    return problem_key(spec.dtype, (spec.batch, spec.c_in, *spec.in_size), (spec.c_out, spec.c_in, *spec.kernel_size),
                       spec.padding, spec.dilation)


def eligible(spec) -> bool:
    return spec.device == "mps" and spec.nd >= 3 and spec.dtype in _DTYPES and spec.metal_ready


def plan(spec, *, force=False) -> tuple:
    """(forward, input_grad, weight_grad) for this convolution: saved, measured now, or the default."""
    from . import rules
    key = key_of(spec)
    if not force:
        for entry in TABLE.find(0, key):
            if _runnable(entry["plan"]):
                return tuple(entry["plan"])
        if not tuning_allowed():
            return rules.conv_plan(spec)
    try:
        entry = measure(spec)
    except RuntimeError:                # out of memory in the middle of a training run: decide another time
        torch.mps.empty_cache()
        return rules.conv_plan(spec)
    TABLE.save(0, key, entry)
    _FORWARD.clear()
    return tuple(entry["plan"])


def _ops():
    from . import conv
    return conv.conv_forward, conv.conv_input_grad, conv.conv_weight_grad


def _runnable(names) -> bool:
    """Does this version of ndtorch still have these implementations?"""
    return all(name in op.impls for name, op in zip(names, _ops()))


@torch.compiler.disable       # called while a model is traced, the compiler would trace the timing code too
def measure(spec) -> dict:
    """Time every pass; {'plan': names, 'ms': their times, 'default_ms': the default plan's}."""
    from . import rules
    default = rules.conv_plan(spec)
    entry = dict(plan=[], ms=[], default_ms=[])
    # Under torch.compile this runs while the model is traced: use real tensors, outside the trace.
    with torch.utils._python_dispatch._disable_current_modes(), torch.no_grad(), torch.autocast("mps", enabled=False):
        rng = torch.Generator("mps").manual_seed(0)

        def randn(*shape):
            return torch.randn(shape, device="mps", generator=rng)

        x = randn(spec.batch, spec.c_in, *spec.in_size).to(spec.dtype)
        w = (randn(spec.c_out, spec.c_in, *spec.kernel_size) / (spec.c_in * prod(spec.kernel_size)) ** 0.5).to(spec.dtype)
        g = randn(spec.batch, spec.c_out, *spec.geometry.out_size).to(spec.dtype)
        tail = (spec.padding, spec.dilation)
        passes = ((x, w, None, *tail), (g, w, spec.in_size, *tail), (x, g, spec.kernel_size, *tail))
        jobs = list(zip(_ops(), default, passes))
        first = [_fastest(op, name, args, _TOLERANCE[spec.dtype]) for op, name, args in jobs]
        for (op, name, args), (best, ms) in zip(jobs, first):
            if best != name:
                again, more = _fastest(op, name, args, _TOLERANCE[spec.dtype], only=(name, best))
                ms = {n: min(ms[n], more[n]) for n in more}
                best = best if again == best and ms[best] < _MARGIN * ms[name] else name
            entry["plan"].append(best)
            entry["ms"].append(round(ms[best], 4))
            entry["default_ms"].append(round(ms[name], 4))
    return entry


def _fastest(op, default, args, tolerance, only=None):
    """(name, {name: best ms}) over the implementations of op (or `only` these) that agree with the default one."""
    runs = {name: functools.partial(op.impls[name][0], *args) for name in only or op.eligible(*args)}
    ref = runs[default]().float()
    norm = ref.norm().item() or 1.0
    runs = {name: run for name, run in runs.items()
            if name == default or (run().float() - ref).norm().item() <= tolerance * norm}
    best = {name: min(_time_ms(run), _time_ms(run)) for name, run in runs.items()}
    fast = min(best.values())
    runs = {name: run for name, run in runs.items() if name == default or best[name] < 2 * fast}
    if len(runs) > 1:
        for _ in range(_ROUNDS):
            for name, run in runs.items():
                best[name] = min(best[name], _time_ms(run))
    winner = min(runs, key=best.get)
    return (winner if best[winner] < _MARGIN * best[default] else default), best


def _time_ms(run, enough=0.002):
    """Mean time of a call, over as many calls as fill 2 ms: one short call would mostly time the synchronization."""
    torch.mps.synchronize()
    start, calls = time.perf_counter(), 0
    while True:
        for _ in range(max(1, calls)):
            run()
        calls += max(1, calls)
        torch.mps.synchronize()
        spent = time.perf_counter() - start
        if spent >= enough or calls >= 64:
            return spent / calls * 1e3


# ------------------------------------------------------------------------------------------
# Forwards without a gradient
_FORWARD: dict = {}     # (dtype, shapes, padding, dilation) -> the forward of the saved plan, or None


def known_forward(dtype, x_shape, w_shape, padding, dilation):
    """The forward kernel a gradient pass would run in this dtype, if this problem has a saved plan and the kernel is
    not PyTorch's; otherwise None. Never measures, so inference on new sizes costs nothing, and a model gives the same
    numbers with and without gradients."""
    if len(x_shape) < 5 or dtype not in _DTYPES or torch.compiler.is_compiling():
        return None
    hot = (dtype, x_shape, w_shape, padding, dilation)
    try:
        return _FORWARD[hot]
    except KeyError:
        found = TABLE.find(0, problem_key(*hot)) if _metal.tensor_ops() else []
        names = [e["plan"][0] for e in found if _runnable(e["plan"])][:1]
        run = _FORWARD[hot] = _ops()[0].impls[names[0]][0] if names and names[0] != "torch" else None
        return run


def clear():
    """Forget the tables loaded in this process (the files stay)."""
    TABLE.clear()
    _FORWARD.clear()
