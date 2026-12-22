"""Measure the fastest kernel for each convolution pass of a network on this GPU, before first use.

Without this, ndtorch measures each new layer shape the first time it runs (about a second per
pass) and saves the choice; this does the same for a whole network up front. See ndtorch.cudnn_tuned (NVIDIA) and ndtorch.metal_tuned (Apple).

    python -m ndtorch.tune                                  # Omnipose's 2D and 3D U-Net, exact fp32
    python -m ndtorch.tune --modes exact,tf32,fp16 --dims 2 --batch 16 --size 256
    python -m ndtorch.tune --force                          # measure again even if saved
    python -m ndtorch.tune --export src/ndtorch/data/cudnn_plans.json   # add this GPU to the shipped tables
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time

import torch

from . import _metal, _platform
from . import cudnn_tuned as ct
from . import metal_tuned as mt
from .conv import ConvSpec

DEFAULTS = {2: dict(batch=8, size=224), 3: dict(batch=4, size=64)}   # Omnipose's training crops
MODE_DTYPE = {"exact": torch.float32, "tf32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def omnipose_layers(dim, batch, size, nchan=1, nbase=(32, 64, 128, 256), nclasses=None, kernel=3):
    """Every convolution in one training step of Omnipose's U-Net (networks/network.py): two kernel-3
    convolutions and a 1x1 shortcut per residual block, down and up, and the 1x1 output layer. Inputs are
    reflect-padded, so the convolutions have padding 0. Returns [(x_shape, w_shape, needs_input_grad)];
    every layer needs its input gradient, the first ones too, because they follow a batch norm."""
    nclasses = nclasses or dim + 2
    nb = (nchan, *nbase)
    sizes = [size // 2 ** level for level in range(len(nbase))]
    pad = kernel // 2
    conv = set()
    for level, s in enumerate(sizes):
        c_in, c = nb[level], nb[level + 1]
        conv |= {(c_in, c, s, kernel), (c, c, s, kernel), (c_in, c, s, 1)}            # down block
        if level + 1 < len(nbase):
            conv |= {(nb[level + 2], c, s, kernel), (nb[level + 2], c, s, 1)}       # up block from below
    conv |= {(nb[-1], nb[-1], sizes[-1], 1), (nb[1], nclasses, sizes[0], 1)}       # bottom up block, output
    layers = []
    for c_in, c_out, s, k in sorted(conv):
        p = pad if k == kernel else 0
        layers.append(((batch, c_in, *(s + 2 * p,) * dim), (c_out, c_in, *(k,) * dim), True))
    return layers


@contextlib.contextmanager
def cudnn_flags(mode, deterministic=True):
    c = torch.backends.cudnn
    saved = (c.deterministic, c.benchmark, c.allow_tf32)
    c.deterministic, c.benchmark, c.allow_tf32 = deterministic, False, mode == "tf32"
    try:
        yield
    finally:
        c.deterministic, c.benchmark, c.allow_tf32 = saved


def tune_layers(layers, modes=("exact",), *, device=0, force=False, deterministic=True, log=print, channels_last=False):
    """Measure (or load) the choice for every pass of every layer in every mode. Returns one row per pass.
    channels_last: the problems with NHWC / NDHWC activations and KRSC filters (a separate key per problem)."""
    cl = bool(channels_last)
    rows = []
    for mode in modes:
        dtype = MODE_DTYPE[mode]
        with cudnn_flags(mode, deterministic), torch.cuda.device(device):
            for x_shape, w_shape, needs_dx in layers:
                nd = len(x_shape) - 2
                padding, dilation = (0,) * nd, (1,) * nd
                y_shape = ct.out_shape("forward", x_shape, w_shape, padding, dilation)
                passes = [("forward", x_shape, w_shape, (padding, dilation)),
                          ("weight_grad", x_shape, y_shape, (tuple(w_shape[2:]), padding, dilation))]
                if needs_dx:
                    passes.insert(1, ("input_grad", y_shape, w_shape, (tuple(x_shape[2:]), padding, dilation)))
                spec = ct._spec(torch.empty(0, device=f"cuda:{device}"), x_shape[0], x_shape[1], w_shape[0],
                                x_shape[2:], w_shape[2:], padding, dilation, dtype)
                for pass_, a, b, extra in passes:
                    t0 = time.perf_counter()
                    key = ct.problem_key(pass_, mode, deterministic, a, b, padding, dilation, cl)
                    had = ct.lookup(device, key) is not None
                    ct.resolve(device, pass_, dtype, tuple(a), tuple(b), padding, dilation,
                               ct._baseline(pass_, (spec, extra), cl), force=force, cl=cl)
                    entry = ct.lookup(device, key, stale_ok=True) or {}
                    rows.append(dict(key=key, mode=mode, pass_=pass_, x=x_shape, w=w_shape, saved=had and not force,
                                     seconds=time.perf_counter() - t0, **entry))
                    if log:
                        r = rows[-1]
                        gain = r.get("baseline_ms", 0) / r["ms"] if r.get("ms") else 1.0
                        how = "saved" if r["saved"] else f"measured {r['seconds']:.1f}s"
                        plan = r.get("plan") or {}
                        how += "  triton" if "triton" in plan else "  cudnn" if plan else ""
                        log(f"  {mode:5} {pass_:11} x{'x'.join(map(str, x_shape)):18} w{'x'.join(map(str, w_shape)):14} "
                            f"{r.get('baseline_ms', float('nan')):8.3f} -> {r.get('ms', float('nan')):8.3f} ms  {gain:4.2f}x  {how}",
                            flush=True)
                torch.cuda.empty_cache()
    return rows


def tune_mac(layers, modes=("exact",), *, force=False, log=print):
    """Measure (or load) the plan of every 3D and 4D layer in every mode on this Mac. Returns one row per layer."""
    rows = []
    for mode in modes:
        for x_shape, w_shape, _ in layers:
            nd = len(x_shape) - 2
            spec = ConvSpec("mps", (_platform.apple_generation(),), MODE_DTYPE[mode], x_shape[0], x_shape[1], w_shape[0],
                            tuple(x_shape[2:]), tuple(w_shape[2:]), (0,) * nd, (1,) * nd)
            if not mt.eligible(spec):
                continue
            t0, key = time.perf_counter(), mt.key_of(spec)
            saved = bool(mt.TABLE.find(0, key)) and not force
            mt.plan(spec, force=force)
            entry = (mt.TABLE.find(0, key) or [{}])[0]
            rows.append(dict(key=key, mode=mode, saved=saved, seconds=time.perf_counter() - t0, **entry))
            if log and entry:
                log(f"  {key:52} {sum(entry['default_ms']):8.2f} -> {sum(entry['ms']):8.2f} ms  {'  '.join(entry['plan'])}", flush=True)
        torch.mps.empty_cache()
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ndtorch.tune", description=__doc__.split("\n\n")[0])
    ap.add_argument("--modes", default="exact", help="comma list of exact, tf32, fp16, bf16 (default: exact)")
    ap.add_argument("--dims", default="2,3")
    ap.add_argument("--batch", type=int, help="batch size (default 8 in 2D, 4 in 3D)")
    ap.add_argument("--size", type=int, help="training crop side (default 224 in 2D, 64 in 3D)")
    ap.add_argument("--nchan", type=int, default=1)
    ap.add_argument("--nclasses", type=int, help="output channels (default: dims + 2, Omnipose's default)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="measure again even if a choice is saved")
    ap.add_argument("--nondeterministic", action="store_true", help="allow nondeterministic plans")
    ap.add_argument("--export", metavar="PATH", help="also write this GPU's choices into a shipped table file")
    ap.add_argument("--channels-last", action="store_true",
                    help="the channels-last problems (NHWC / NDHWC), as Omnipose's channels-last training runs them")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--json", metavar="PATH", help="write every row as JSON")
    a = ap.parse_args(argv)
    mac = _metal.available() and _metal.tensor_ops()
    if not mac and not ct.available():
        print("ndtorch.tune: nothing to do. It needs an NVIDIA GPU with cudnn-frontend (pip install nvidia-cudnn-frontend), "
              "or an Apple GPU with macOS 26.")
        return 0
    log = None if a.quiet else print
    t0 = time.perf_counter()
    table = mt.TABLE if mac else ct.TABLE
    print(f"ndtorch.tune: {table.device(a.device)}; cache {table.path()}", flush=True)
    rows = []
    for dim in map(int, a.dims.split(",")):
        d = DEFAULTS[dim]
        layers = omnipose_layers(dim, a.batch or d["batch"], a.size or d["size"], nchan=a.nchan, nclasses=a.nclasses)
        if mac:
            rows += tune_mac(layers, a.modes.split(","), force=a.force, log=log)
            continue
        rows += tune_layers(layers, a.modes.split(","), device=a.device, force=a.force,
                            deterministic=not a.nondeterministic, log=log, channels_last=a.channels_last)
    if a.export:
        n = table.export(a.export, a.device, {r["key"] for r in rows})
        print(f"ndtorch.tune: wrote {n} choices to {a.export}")
    if mac:
        default, best = (sum(sum(r.get(k, ())) for r in rows) for k in ("default_ms", "ms"))
        print(f"ndtorch.tune: {len(rows)} layers ({sum(r['saved'] for r in rows)} already saved) in {time.perf_counter() - t0:.0f} s; "
              f"all passes once: {default:.1f} -> {best:.1f} ms")
        return 0
    measured = [r for r in rows if not r["saved"]]
    faster = [r for r in rows if r.get("plan")]
    triton = [r for r in faster if "triton" in r["plan"]]
    base = sum(r.get("baseline_ms", 0) for r in rows)
    best = sum(r.get("ms", 0) for r in rows)
    print(f"ndtorch.tune: {len(rows)} passes ({len(measured)} measured, {len(rows) - len(measured)} already saved) "
          f"in {time.perf_counter() - t0:.0f} s; a measured plan beats the default on {len(faster)} "
          f"({len(triton)} Triton, {len(faster) - len(triton)} cuDNN); "
          f"all passes once: {base:.1f} -> {best:.1f} ms ({base / best if best else 1:.2f}x)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"device": ct.device_info(a.device), "rows": rows}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
