"""Time each convolution pass, Metal vs PyTorch, on UNet-like shapes.

    python bench/bench_conv.py --out bench/results/conv_<host>.json [--quick]
"""
import argparse, json, math, os, socket, subprocess, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ndtorch import conv as cv  # noqa: E402

SHAPES = [  # (batch, c_in, c_out, spatial, k): the levels of a 3D UNet at 64^3, then 2D, 4D, 1x1
    (4, 32, 32, (64,) * 3, 3), (4, 64, 64, (32,) * 3, 3), (4, 128, 128, (16,) * 3, 3),
    (4, 256, 256, (8,) * 3, 3), (4, 1, 32, (64,) * 3, 3), (4, 32, 4, (64,) * 3, 1),
    (4, 32, 64, (64,) * 3, 1), (1, 32, 32, (128,) * 3, 3),
    (8, 32, 32, (256, 256), 3), (8, 128, 128, (64, 64), 3),
    (1, 16, 16, (8, 64, 64, 64), 3), (1, 32, 32, (16, 32, 32, 32), 3), (1, 64, 64, (8, 16, 16, 16), 3)]


def t_ms(fn, reps):
    fn(); torch.mps.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dtypes", default="float32,float16,bfloat16")
    a = ap.parse_args()
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    R = []
    for dn in a.dtypes.split(","):
        dt = getattr(torch, dn)
        for B, ci, co, sp, k in SHAPES[:4] if a.quick else SHAPES:
            p = k // 2
            x = torch.randn(B, ci, *sp, device="mps", dtype=dt)
            w = torch.randn(co, ci, *(k,) * len(sp), device="mps", dtype=dt) * 0.05
            gy = torch.randn(B, co, *sp, device="mps", dtype=dt)
            reps = 3 if math.prod(sp) * B * max(ci, co) > 2e8 else 8
            passes = {
                "fwd": (lambda: cv.forward_torch(x, w, None, p), lambda: cv.forward_metal(x, w, None, p)),
                "dgrad": (lambda: cv.input_grad_torch(gy, w, sp, p), lambda: cv.input_grad_metal(gy, w, sp, p)),
                "wgrad": (lambda: cv.weight_grad_torch(x, gy, k, p), lambda: cv.weight_grad_metal(x, gy, k, p)),
            }
            rec = {"chip": chip, "dtype": dn, "shape": [B, ci, co, list(sp), k],
                   "gflop": 2 * B * math.prod(sp) * ci * co * k ** len(sp) / 1e9}
            line = []
            for name, (ft, fm) in passes.items():
                rec[f"{name}_torch_ms"] = t_ms(ft, reps)
                rec[f"{name}_metal_ms"] = t_ms(fm, reps)
                line.append(f"{name} {rec[f'{name}_torch_ms']:7.1f}/{rec[f'{name}_metal_ms']:7.1f}")
            R.append(rec)
            print(f"{dn:8} B{B} {ci:>3}->{co:<3} {'x'.join(map(str, sp)):>12} k{k} | torch/metal ms: " + " | ".join(line), flush=True)
            del x, w, gy; torch.mps.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"host": socket.gethostname(), "chip": chip, "torch": torch.__version__, "results": R}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
