"""Operations with several implementations and a rule that picks one.

An `Op` maps implementation names to (function, eligible). Which one runs is decided by the
op's rule in `ndtorch.rules`: a cheap function of the arguments and the hardware, written from
benchmarks on every platform we test (bench/sweep.py). Only convolution times its kernels, once per shape
(cudnn_tuned, metal_tuned).

`force(op_name, impl)` pins an implementation, for benchmarks and tests.
"""
from __future__ import annotations

import contextlib
from typing import Callable

_FORCED: dict[str, str] = {}


class Op:
    def __init__(self, name: str, impls: dict[str, tuple[Callable, Callable]]):
        self.name = name
        self.impls = impls
        self.reference = next(iter(impls))  # always eligible
        # The rule is bound here, not on first use: a lazily cached attribute changes the Op's __dict__
        # after torch.compile has traced it, which fails a Dynamo guard and recompiles the whole graph
        # on the second call. The first call then ran a separately compiled graph, which with
        # TORCHINDUCTOR_DETERMINISTIC=1 gave different numbers from every later call.
        from . import rules
        rule = getattr(rules, name, None)
        if rule is not None:
            self.rule = rule

    def eligible(self, *args) -> list[str]:
        return [n for n, (_, ok) in self.impls.items() if ok(*args)]

    def choose(self, *args) -> str:
        if _FORCED:
            forced = _FORCED.get(self.name)
            if forced is not None and self.impls[forced][1](*args):
                return forced
        return self.rule(*args)

    def __call__(self, *args):
        name = self.choose(*args) if _FORCED else self.rule(*args)   # called once per layer per pass: kept short
        return self.impls[name][0](*args)


@contextlib.contextmanager
def force(op_name: str, impl: str):
    """Run `op_name` with implementation `impl` (where eligible) inside the block."""
    previous = _FORCED.get(op_name)
    _FORCED[op_name] = impl
    try:
        yield
    finally:
        if previous is None:
            _FORCED.pop(op_name, None)
        else:
            _FORCED[op_name] = previous


def always(*_):
    return True
