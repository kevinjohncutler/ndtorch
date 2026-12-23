# ndtorch

[![Tests](https://github.com/kevinjohncutler/ndtorch/actions/workflows/tests.yml/badge.svg)](https://github.com/kevinjohncutler/ndtorch/actions/workflows/tests.yml)

Fast, reproducible PyTorch operations in 1 to 4 dimensions, for NVIDIA and Apple GPUs.

```python
import ndtorch

model = ndtorch.convert(model)            # switch an existing model's layers, in place
y = ndtorch.conv_nd(x, w, b, padding=1)   # or call the operations directly
```

- **Faster training.** Custom Metal and Triton kernels, and the fastest cuDNN kernel for each layer on your GPU.
- **Repeatable results.** Training twice from the same seed gives the same weights, bit for bit.
- **The same call from 1D to 4D.** PyTorch's own convolution stops at 3D.

## Install

```bash
pip install ndtorch          # Apple GPUs and CPU
pip install "ndtorch[cuda]"  # NVIDIA GPUs
```

It needs PyTorch 2.10 or newer. On Macs, the fast convolution kernels need macOS 26; older versions use PyTorch's.

The package named `torchnd` is a different project. Use it if you need complex numbers, transposed convolution in any
dimension, or exact adjoints.

## What is in it

| Operation | Notes |
|---|---|
| `conv_nd` | Fast kernels for stride 1 and one group, PyTorch's otherwise |
| `pad_nd` | Constant, reflect, replicate, and circular |
| `max_pool_nd`, `upsample_nearest_nd` | Whole-number factors |
| `grid_sample_nd`, `take_nd` | Interpolated and whole-pixel sampling |
| `affine_grid_nd`, `random_rotation`, `plane_rotation` | Rotations in any dimension |
| `gaussian_blur_nd`, `max_filter_nd` | Separable filters |

There are matching layers: `ConvNd`, `BatchNormNd`, `MaxPoolNd`, and `UpsampleNearestNd`.

`convert(model)` switches the model's convolution, batch-norm, and nearest-upsampling layers. Weights, `state_dict` keys,
and `isinstance` checks stay the same, and `convert(model, undo=True)` switches back.

`fuse(model)` runs each `nn.Sequential(BatchNorm, ReLU, Conv)` with reflect padding as one operation in training, for models
trained without `torch.compile`. Omnipose's U-Net trains 1 to 7% faster with it on an M5 Max, and
3 to 9% faster on an RTX 5060 Ti (in 3D, only without mixed precision). Compiling gains more.

## Speed

One training step of [Omnipose](https://github.com/kevinjohncutler/omnipose)'s U-Net, compared with stock PyTorch at the
same precision. "Exact" is fp32 without TF32, and "mixed" is fp16 autocast.

| GPU | 2D exact | 2D mixed | 3D exact | 3D mixed |
|---|---|---|---|---|
| RTX 5060 Ti | 1.25x | 1.07x | 2.05x | 1.14x |
| RTX 4090 | 1.04x | 0.87x | 1.57x | 1.05x |
| TITAN RTX | 1.07x | 1.08x | 1.10x | 1.10x |

The slow case, 0.87x, is limited by the CPU: launching ndtorch's kernels takes more Python time than launching PyTorch's.
Capturing the step as a CUDA graph removes that cost and makes it 1.33x faster than stock.

On Apple GPUs the largest gain is the weight gradient of 3D convolution (32 channels, 64³, batch 4, fp32): 75 to 12 ms
on an M5 Max, and 163 to 29 ms on an M1 Ultra.

## First use

The best kernel depends on the GPU, so ndtorch times the candidates the first time it trains with a new layer shape. That
happens once, and the choice is saved. It takes about a second per layer and pass on NVIDIA GPUs, and about a second per
layer on Macs, in 3D and 4D only. Results for Omnipose's U-Net are included for the three GPUs above, the M1 Ultra, and
the M5 Max.

```bash
python -m ndtorch.tune   # measure Omnipose's U-Net ahead of time
```

| Variable | Effect |
|---|---|
| `NDTORCH_TUNE=0` | Never measure; use saved choices or the defaults |
| `NDTORCH_CUDNN=0` | Turn measured kernels off on NVIDIA GPUs |
| `NDTORCH_CACHE_DIR` | Where choices are saved |

## Reproducibility

On NVIDIA GPUs, ask PyTorch for repeatable results, and ndtorch follows:

```python
torch.backends.cudnn.deterministic = True
```

On Apple GPUs there is nothing to set. Results repeat on the same machine and software, not across different GPUs.
[docs/design.md](https://github.com/kevinjohncutler/ndtorch/blob/main/docs/design.md) explains how this works and how
kernels are chosen.

## Development

```bash
pip install -e ".[test]"
pytest
```

GPU tests run when a GPU is present and are skipped otherwise.

## License

BSD 3-Clause
