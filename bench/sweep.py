"""Time every implementation of every ndtorch op on cases sized like Omnipose's use, on this
machine's GPU (CUDA or MPS). The rules in src/ndtorch/rules.py are written from these results.

    python bench/sweep.py --out bench/results/sweep_<host>.json [--quick]

For each case the record holds the time of each eligible implementation, the implementation
the current rules pick, and the baseline: what Omnipose runs today (PyTorch's op, with
Omnipose's pinned cuDNN settings on CUDA: deterministic, no autotuning, no TF32).
"""
from __future__ import annotations

import argparse, contextlib, json, os, platform, socket, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ndtorch import _platform, conv, filters, layers, sample  # noqa: E402
from ndtorch.dispatch import Op  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "mps"


def sync():
    (torch.cuda.synchronize if DEV == "cuda" else torch.mps.synchronize)()


@contextlib.contextmanager
def cudnn_settings(name):
    """'omnipose': deterministic, no benchmark, no TF32 (networks/precision.py); 'free': PyTorch defaults + autotune."""
    if DEV != "cuda":
        yield
        return
    b = torch.backends
    saved = (b.cudnn.deterministic, b.cudnn.benchmark, b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32)
    if name == "omnipose":
        b.cudnn.deterministic, b.cudnn.benchmark, b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32 = True, False, False, False
    else:
        b.cudnn.deterministic, b.cudnn.benchmark, b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32 = False, True, True, True
    try:
        yield
    finally:
        b.cudnn.deterministic, b.cudnn.benchmark, b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32 = saved


def t_ms(fn, args, backward, budget_s=2.0):
    def run():
        if backward:
            a = [x.detach().requires_grad_() if torch.is_tensor(x) and x.is_floating_point() else x for x in args]
            y = fn(*a)
            y.backward(torch.ones_like(y))
        else:
            with torch.no_grad():
                fn(*args)
    run(); run(); sync()
    t = time.perf_counter(); run(); sync()
    once = time.perf_counter() - t
    reps = max(3, min(50, int(budget_s / max(once, 1e-4))))
    t = time.perf_counter()
    for _ in range(reps):
        run()
    sync()
    return (time.perf_counter() - t) / reps * 1000


def dtypes():
    out = [torch.float32, torch.float16]
    if DEV == "mps" or torch.cuda.get_device_capability()[0] >= 8:
        out.append(torch.bfloat16)
    return out


def conv_cases(quick):
    shapes = [  # (batch, c_in, c_out, spatial, k): UNet levels in 2D, 3D, and 4D
        (8, 32, 32, (256, 256), 3), (8, 64, 64, (128, 128), 3), (8, 128, 128, (64, 64), 3), (8, 256, 256, (32, 32), 3),
        (4, 1, 32, (64,) * 3, 3), (4, 32, 32, (64,) * 3, 3), (4, 64, 64, (32,) * 3, 3), (4, 128, 128, (16,) * 3, 3),
        (4, 256, 256, (8,) * 3, 3), (4, 32, 4, (64,) * 3, 1), (2, 32, 32, (96,) * 3, 3),
        (1, 16, 16, (8, 64, 64, 64), 3), (1, 32, 32, (16, 32, 32, 32), 3), (1, 64, 64, (8, 16, 16, 16), 3)]
    if quick:
        shapes = shapes[1:2] + shapes[5:6] + shapes[-2:-1]
    for dt in dtypes():
        for B, ci, co, sp, k in shapes:
            nd, p = len(sp), (k // 2,) * len(sp)
            d = (1,) * nd
            x = torch.randn(B, ci, *sp, device=DEV, dtype=dt)
            w = torch.randn(co, ci, *(k,) * nd, device=DEV, dtype=dt) * 0.05
            gy = torch.randn(B, co, *sp, device=DEV, dtype=dt)
            label = f"{B}x{ci}->{co} {'x'.join(map(str, sp))} k{k}"
            yield conv.conv_forward, (x, w, None, p, d), label, dt, False
            yield conv.conv_input_grad, (gy, w, tuple(sp), p, d), label, dt, False
            yield conv.conv_weight_grad, (x, gy, (k,) * nd, p, d), label, dt, False
            if k == 3 and nd in (2, 3):  # Omnipose's form: reflect-padded input, padding=0
                xp = torch.randn(B, ci, *(s + 2 for s in sp), device=DEV, dtype=dt)
                z = (0,) * nd
                yield conv.conv_input_grad, (gy, w, tuple(s + 2 for s in sp), z, d), label + " pad0", dt, False
                yield conv.conv_weight_grad, (xp, gy, (k,) * nd, z, d), label + " pad0", dt, False


def other_cases(quick):
    f32 = torch.float32
    acts = [(8, 32, (256, 256)), (4, 32, (64,) * 3), (4, 128, (16,) * 3), (1, 16, (16, 48, 48, 48))]
    for B, C, sp in acts[:2] if quick else acts:
        x = torch.randn(B, C, *sp, device=DEV)
        label = f"{B}x{C} {'x'.join(map(str, sp))}"
        nd = len(sp)
        yield layers._pad, (x, ((1, 1),) * nd, "reflect"), label, f32, True
        yield layers._max_pool, (x, (2,) * nd), label, f32, True
        yield layers._upsample, (x[(..., *(slice(0, s // 2) for s in sp))].contiguous(), (2,) * nd), label + " /2", f32, True
        bn = layers.BatchNormNd(C).to(DEV).train()
        yield layers._batch_norm, (x, bn), label, f32, True
    yield layers._batch_norm, (torch.randn(2, 32, 96, 96, 96, device=DEV), layers.BatchNormNd(32).to(DEV).train()), "2x32 96^3", f32, True
    for label, x, g, pad, ac in [
            ("2D flow at 300k points", torch.randn(1, 2, 1024, 1024, device=DEV), torch.rand(1, 1, 300000, 2, device=DEV) * 2 - 1, "border", True),
            ("3D flow at 200k points", torch.randn(1, 3, 128, 128, 128, device=DEV), torch.rand(1, 1, 1, 200000, 3, device=DEV) * 2 - 1, "border", True),
            ("2D warp 8x3 256^2", torch.randn(8, 3, 256, 256, device=DEV), torch.rand(8, 256, 256, 2, device=DEV) * 2 - 1, "zeros", False),
            ("3D warp 4x3 64^3", torch.randn(4, 3, 64, 64, 64, device=DEV), torch.rand(4, 64, 64, 64, 3, device=DEV) * 2 - 1, "zeros", False),
            ("4D warp 1x3 16x48^3", torch.randn(1, 3, 16, 48, 48, 48, device=DEV), torch.rand(1, 16, 48, 48, 48, 4, device=DEV) * 2 - 1, "zeros", False)]:
        if quick and "4D" not in label and "3D flow" not in label:
            continue
        yield sample._grid_sample, (x, g, "bilinear", pad, ac), label, f32, True
    for label, x, s in [("2D 512^2 sigma 3", torch.randn(1, 1, 512, 512, device=DEV), 3.0),
                        ("3D 96^3 sigma 2", torch.randn(1, 1, 96, 96, 96, device=DEV), 2.0),
                        ("4D 16x48^3 sigma 1.5", torch.randn(1, 1, 16, 48, 48, 48, device=DEV), 1.5)]:
        yield filters._blur, (x, s, 4.0, "reflect"), label, f32, False
    for label, x in [("2D 8x512^2", torch.rand(8, 1, 512, 512, device=DEV)), ("3D 2x96^3", torch.rand(2, 1, 96, 96, 96, device=DEV)),
                     ("4D 16x48^3", torch.rand(1, 1, 16, 48, 48, 48, device=DEV))]:
        yield filters._max_filter, (x, 3), label, f32, False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    meta = {"host": socket.gethostname(), "device": _platform.describe(), "torch": torch.__version__,
            "os": platform.platform(), "backend": DEV}
    print(meta, flush=True)
    R = []
    for op, args, label, dt, backward in [*conv_cases(a.quick), *other_cases(a.quick)]:
        op: Op
        rec = {"op": op.name, "case": label, "dtype": str(dt)[6:], "ms": {}, "errors": {}}
        for name in op.impls:
            configs = ("omnipose", "free") if (DEV == "cuda" and op.name.startswith("conv") and name.startswith("torch")) else ("omnipose",)
            for cfg in configs:
                key = name if (len(configs) == 1 and not name.startswith("torch")) or DEV != "cuda" or not op.name.startswith("conv") else f"{name}[{cfg}]"
                with cudnn_settings(cfg):  # eligibility can depend on cuDNN flags (e.g. TF32)
                    if not op.impls[name][1](*args):
                        continue
                    try:
                        rec["ms"][key] = t_ms(op.impls[name][0], args, backward)
                    except Exception as e:  # record, keep going
                        rec["errors"][key] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        ref = op.reference + ("[omnipose]" if f"{op.reference}[omnipose]" in rec["ms"] else "")
        rec["baseline"] = ref if ref in rec["ms"] else None
        with cudnn_settings("omnipose"):  # rules may depend on cuDNN flags; judge them under the baseline's
            rec["rule"] = op.choose(*args)
        R.append(rec)
        best = min(rec["ms"], key=rec["ms"].get) if rec["ms"] else None
        line = "  ".join(f"{k} {v:8.2f}" for k, v in rec["ms"].items())
        print(f"{op.name:17} {rec['dtype']:8} {label:30} {line}   best={best} rule={rec['rule']}"
              + (f"  ERR {rec['errors']}" if rec["errors"] else ""), flush=True)
        if DEV == "mps":
            torch.mps.empty_cache()
        else:
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"meta": meta, "results": R}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
