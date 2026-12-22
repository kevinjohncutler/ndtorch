import os
import tempfile

import pytest
import torch

# Choices measured by tests stay out of the user's cache.
os.environ.setdefault("NDTORCH_CACHE_DIR", tempfile.mkdtemp(prefix="ndtorch-tests-"))


@pytest.fixture(autouse=True)
def exact_fp32_on_cuda():
    """Tests compare against PyTorch at fp32 tolerances. PyTorch leaves TF32 on for cuDNN by default,
    which lets a measured cuDNN plan (ndtorch.cudnn_tuned) use TF32 where PyTorch's pick did not
    (about 3e-4 apart), so CUDA tests run with TF32 off unless they set it themselves."""
    if not torch.cuda.is_available():
        yield
        return
    saved = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = saved
