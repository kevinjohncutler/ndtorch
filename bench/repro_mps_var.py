"""Standalone reproduction: torch.var / var_mean / F.batch_norm on MPS give wrong, run-dependent
results for large 3D tensors on some Macs (seen on Apple M5 Max, macOS 27.2.1, PyTorch 2.14.1;
not on M1 Ultra, macOS 27.0.1). mean() and sum() stay correct.

    python bench/repro_mps_var.py
"""
import platform, subprocess
import torch
import torch.nn.functional as F

torch.manual_seed(0)
x = torch.randn(2, 32, 96, 96, 96) * 2 + 1
dims = (0, 2, 3, 4)
ref_var = x.double().var(dims, unbiased=False)
ref_bn = F.batch_norm(x.double(), None, None, training=True)
xm = x.to("mps")
rel = lambda a, b: ((a.cpu().double() - b).norm() / b.norm()).item()
chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
print(f"{chip}, macOS {platform.mac_ver()[0]}, torch {torch.__version__}")
for name, fn, ref in [("var", lambda: xm.var(dims, unbiased=False), ref_var),
                      ("var_mean[0]", lambda: torch.var_mean(xm, dims, unbiased=False)[0], ref_var),
                      ("batch_norm", lambda: F.batch_norm(xm, None, None, training=True), ref_bn),
                      ("two-pass mean((x-mean)^2)", lambda: (xm - xm.mean(dims, keepdim=True)).square().mean(dims), ref_var)]:
    errs = []
    for i in range(10):
        y = torch.zeros(1 << (20 + i % 3), device="mps")  # vary allocator state between runs
        errs.append(rel(fn(), ref))
        del y
    print(f"{name:28} wrong {sum(e > 1e-4 for e in errs)}/10   worst rel err {max(errs):.1e}")
