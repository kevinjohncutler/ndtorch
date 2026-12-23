# Design notes

## Choosing an implementation

Each operation has several implementations, PyTorch's own among them. A fixed rule in `src/ndtorch/rules.py` picks one from
the shape, precision, and hardware. The rules come from timings by `bench/sweep.py`, and nothing is timed at run time.
Convolution is the exception: its kernels are measured, as described below.

When the rule picks PyTorch for all three passes of a convolution (forward, input gradient, and weight gradient), `conv_nd`
is simply PyTorch's convolution, with no wrapper around it.

`ndtorch.dispatch.force(op_name, implementation)` pins a choice inside a `with` block, for tests and benchmarks.

## Metal convolution kernels

Pad the input, and place the output at the origin of the same padded grid. Each kernel tap then reads the input at a fixed
offset from the output position, in any number of dimensions, so a convolution is a sum of matrix products:

    y[o, q]     = sum_t sum_c W[o, c, t] X[c, q + shift_t]      forward
    dW[o, c, t] = sum_q       G[o, q]    X[c, q + shift_t]      weight gradient

Nothing is rearranged and there are no bounds checks. The input gradient is the forward pass with the kernel flipped and
transposed. On chips with matrix units (M5), the products run on them.

A first layer has one or a few input channels, too few for matrix products to pay off. In 3D it has a forward kernel of its
own, which reads PyTorch's layout directly: 0.5 ms against 4.0 ms on an M5 Max, and 1.2 ms against 9.8 ms on an M1 Ultra
(1 to 32 channels, 64³, batch 4, fp32).

## Measured kernels on Apple GPUs

For each 3D and 4D convolution, ndtorch times every kernel that can run each pass, PyTorch's included. Another kernel
replaces the default only if it is 5% faster twice and gives the same result to the precision in use. In 1D and 2D PyTorch's
kernels were the fastest, or within noise, on both Macs we measured, so nothing is timed there.

The display and other programs share the GPU and disturb single timings, so the kernels take turns and each one's best time
counts. In three separate runs on two Macs in everyday use, 235 of 240 choices were the same every time.

## Measured kernels on NVIDIA GPUs

In deterministic mode PyTorch runs the first kernel cuDNN suggests, which is often not the fastest deterministic one. With
`nvidia-cudnn-frontend` installed, ndtorch times every deterministic cuDNN kernel for each layer, plus its own Triton
kernel for fp32. It keeps the fastest if that beats the default by 3% and gives the same result to the precision in use.

The Triton kernel matters most in exact fp32 in 3D, where cuDNN cannot use tensor cores. On an RTX 5060 Ti it takes 27.9 ms
for all the forward passes of a 3D U-Net, against 59.8 ms for cuDNN's best.

## Where choices are saved

Choices are looked up in the user cache, then in the tables that come with the package, and measured only if neither has
them. They match by exact shape, because a kernel that wins at batch 8 can lose at batch 32. Inference never measures. It
uses the choice made in training if there is one.

## Reproducibility

These PyTorch operations can give different gradients from one run to the next. ndtorch replaces them:

| Operation | Where | Replacement |
|---|---|---|
| Reflect and replicate padding | CUDA | Border values are added in rounds that never touch an element twice |
| Nearest upsampling | Apple GPUs in 3D, and all GPUs under `torch.compile` | A sum over each block |
| Reading values at repeated positions | All GPUs | `take_nd` adds in 64-bit integers, where order does not matter |

Compiled and uncompiled runs each repeat, but they do not match each other.

## Compiling

PyTorch saves compiled code on disk, but not for a model that contains custom autograd functions. While compiling, ndtorch
therefore uses registered operators with their own gradients (`src/ndtorch/_ops.py`). From the second run on, a compiled 3D
U-Net starts in 2 to 3 seconds instead of 7 to 11 on NVIDIA GPUs. Each operator carries a fingerprint of ndtorch's code, so a
new version never reuses saved code from an old one.

On an M5 Max (macOS 27.2.1, PyTorch 2.14.1), PyTorch's variance and batch norm sometimes return wrong values for large 3D
tensors. `BatchNormNd` avoids the faulty kernel, and `bench/repro_mps_var.py` reproduces the problem.

## Getting the most speed

- **Use channels-last with mixed precision on NVIDIA GPUs, and only then.** cuDNN's fp16 kernels read that layout. On an
  RTX 5060 Ti a full training step is 1.30x faster in 2D and 1.47x in 3D. In exact fp32 it is slower: 0.82x and 0.54x.
  Convert the model with `model.to(memory_format=...)` and each input with `ndtorch.to_channels_last`. On Macs, keep
  PyTorch's default order.
- **Capture the step as a CUDA graph** if the CPU is the bottleneck, which is common in 2D with mixed precision. On an RTX
  4090 this took a step from 73.6 to 47.9 ms.
- **With `torch.compile`, pass `options={"layout_optimization": False}`.** Otherwise it moves 2D inference to
  channels-last, which is slower in fp32.
- **If compiling a 3D network fails with an `InductorError` such as `AssertionError: 256 v.s. 64`**, add
  `"triton.mix_order_reduction": False` to those options. This is a bug in PyTorch 2.15: its compiler fuses two batch-norm
  sums of different layouts, then fails its own check.
