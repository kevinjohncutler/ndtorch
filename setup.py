"""Metadata lives in pyproject.toml. This file only adds the install-time tuning hook.

After a source or editable install builds the package, `python -m ndtorch.tune` measures the
fastest cuDNN plan for Omnipose's convolutions on this machine's GPU and saves them in the user
cache (ndtorch.cudnn_tuned), so the first training step does not have to. It is skipped, never
failing the install, when:
  * NDTORCH_TUNE=0 or NDTORCH_NO_TUNE=1 is set (CI, Docker images, cross builds);
  * the build interpreter has no PyTorch with CUDA, which is the case under pip's default build
    isolation (use --no-build-isolation, or run `python -m ndtorch.tune` after installing);
  * cudnn-frontend is not installed (the `cuda` extra).
Wheels cannot run code at install time; for them the choice is measured at first use instead,
unless the GPU is in the tables shipped in ndtorch/data/cudnn_plans.json.
"""
import os
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

HERE = os.path.dirname(os.path.abspath(__file__))


class build_py(_build_py):
    def run(self):
        super().run()
        if os.environ.get("NDTORCH_TUNE") == "0" or os.environ.get("NDTORCH_NO_TUNE"):
            return
        probe = "import torch, cudnn; raise SystemExit(0 if torch.cuda.is_available() else 1)"
        try:
            ok = subprocess.run([sys.executable, "-c", probe], capture_output=True, timeout=120).returncode == 0
        except Exception:
            ok = False
        if not ok:
            print("[ndtorch] no CUDA PyTorch with cudnn-frontend in the build environment; cuDNN plans "
                  "will be measured at first use (or run `python -m ndtorch.tune`).")
            return
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [os.path.join(HERE, "src"), *filter(None, [os.environ.get("PYTHONPATH")])]))
        try:
            subprocess.run([sys.executable, "-m", "ndtorch.tune", "--quiet"], env=env, timeout=900, check=False)
        except Exception as exc:  # never fail the install over tuning
            print(f"[ndtorch] tuning skipped ({exc!r}); plans will be measured at first use.")


setup(cmdclass={"build_py": build_py})
