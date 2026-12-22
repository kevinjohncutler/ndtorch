"""Time every non-convolution op's candidates against PyTorch's version, forward + backward.

    python bench/bench_ops.py --out bench/results/ops_<host>.json
"""
import argparse, json, os, socket, subprocess, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ndtorch import filters, layers, sample  # noqa: E402

dev = "mps"


def t_ms(fn, args, reps=10):
    def run():
        a = [x.detach().requires_grad_() if torch.is_tensor(x) and x.is_floating_point() else x for x in args]
        y = fn(*a)
        if y.requires_grad:
            y.sum().backward()
    run(); torch.mps.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        run()
    torch.mps.synchronize()
    return (time.perf_counter() - t) / reps * 1000


def cases():
    for C, S in ((32, 64), (128, 16)):
        x = torch.randn(4, C, S, S, S, device=dev)
        yield layers._pad, (x, ((1, 1),) * 3, "reflect"), f"pad reflect 4x{C}x{S}^3"
        yield layers._max_pool, (x, (2, 2, 2)), f"max_pool 4x{C}x{S}^3"
        yield layers._upsample, (x, (2, 2, 2)), f"upsample x2 4x{C}x{S}^3"
    x4 = torch.randn(1, 16, 16, 48, 48, 48, device=dev)
    yield layers._pad, (x4, ((1, 1),) * 4, "reflect"), "pad reflect 1x16x16x48^3 (4D)"
    yield layers._max_pool, (x4, (2,) * 4), "max_pool 1x16x16x48^3 (4D)"
    yield layers._upsample, (torch.randn(1, 16, 8, 24, 24, 24, device=dev), (2,) * 4), "upsample x2 1x16x8x24^3 (4D)"
    yield sample._grid_sample, (torch.randn(1, 3, 16, 48, 48, 48, device=dev), torch.rand(1, 16, 48, 48, 48, 4, device=dev) * 2 - 1,
                                "bilinear", "zeros", False), "grid_sample 4D dense warp 16x48^3"
    yield filters._blur, (torch.randn(1, 1, 16, 48, 48, 48, device=dev), 1.5, 4.0, "reflect"), "gaussian blur sigma 1.5, 16x48^3 (4D)"
    yield filters._max_filter, ((torch.rand(1, 1, 16, 48, 48, 48, device=dev) > 0.9).float(), 3), "max filter 3, 16x48^3 (4D)"
    x2 = torch.randn(8, 32, 256, 256, device=dev)
    yield layers._pad, (x2, ((1, 1),) * 2, "reflect"), "pad reflect 8x32x256^2"
    img = torch.randn(4, 3, 64, 64, 64, device=dev)
    yield sample._grid_sample, (img, torch.rand(4, 64, 64, 64, 3, device=dev) * 2 - 1, "bilinear", "zeros", False), "grid_sample 3D dense warp"
    yield sample._grid_sample, (img, torch.rand(4, 1, 1, 200000, 3, device=dev) * 2 - 1, "bilinear", "border", True), "grid_sample 3D 200k points"
    flow = torch.randn(1, 2, 1024, 1024, device=dev)
    yield sample._grid_sample, (flow, torch.rand(1, 1, 300000, 2, device=dev) * 2 - 1, "bilinear", "border", True), "grid_sample 2D 300k points"
    vol = torch.randn(1, 1, 96, 96, 96, device=dev)
    yield filters._blur, (vol, 2.0, 4.0, "reflect"), "gaussian blur sigma 2, 96^3"
    yield filters._blur, (torch.randn(1, 1, 512, 512, device=dev), 3.0, 4.0, "reflect"), "gaussian blur sigma 3, 512^2"
    m = (torch.rand(2, 1, 96, 96, 96, device=dev) > 0.9).float()
    yield filters._max_filter, (m, 3), "max filter 3, 2x96^3"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    R = []
    for op, args, label in cases():
        times = {n: t_ms(op.impls[n][0], args) for n in op.eligible(*args)}
        chosen = min(times, key=times.get)
        R.append({"op": op.name, "case": label, "ms": times, "chosen": chosen})
        print(f"{label:34} " + "  ".join(f"{n} {t:7.2f} ms" for n, t in times.items()) + f"   -> {chosen}", flush=True)
    json.dump({"host": socket.gethostname(), "chip": chip, "torch": torch.__version__, "results": R}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
