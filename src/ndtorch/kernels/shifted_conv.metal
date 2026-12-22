// Stride-1 convolution in any number of spatial dimensions as shifted matrix products,
// run on Metal Performance Primitives (matmul2d), which uses the GPU's matrix units where
// they exist (the M5 family's per-core neural accelerators).
//
// The idea. Pad the input x by the convolution padding and flatten it over that padded grid.
// Embed the output at the origin of the same grid (row-major, zeros elsewhere). Then kernel
// tap t reads x at a constant flat offset shift[t] from the output position q:
//
//     y[o, q]     = sum_t sum_c  W[o, c, t] * X[c, q + shift[t]]        (forward)
//     dW[o, c, t] = sum_q        G[o, q]    * X[c, q + shift[t]]        (weight gradient)
//
// so every tap is an ordinary GEMM on a strided view of device memory: no im2col and no
// bounds checks (grid positions outside the real output are either never stored, or carry
// zeros in G). The input gradient is the forward of grad_out with the flipped, transposed
// kernel, so it needs no kernel of its own. Dimensionality only enters the host code
// that builds shift[] (ndtorch/conv.py).
//
// Operand layouts, per image (all row-major, innermost last):
//   X  (x_len, C)  channels-last padded input; x_len = rows of the grid + max(shift)
//   G  (O, g_len)  channel-major grad_out embedded in the grid (weight gradient)
//   W  (taps, O, C)                                            (forward)
//   Y  (O, g_len)  channel-major output on the grid             (forward)
// MPP tensors list extents innermost first, so a row-major (rows x cols) matrix has
// extents (cols, rows) and strides (1, row_stride).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Must match ndtorch/conv.py: _Geometry.params().
struct ShiftedParams {
  int c;          // input channels
  int o;          // output channels
  int taps;
  int g_len;      // grid positions per image, rounded up to the tile
  int x_len;      // rows of X per image
  int chunk_len;  // weight gradient: grid positions per z slice
  int chunks;     // weight gradient: z slices per image
};

template <typename T>
using Matrix = tensor<device T, dextents<int32_t, 2>, tensor_inline>;

// Row-major (rows x cols) matrix with the given row stride, as an MPP tensor.
template <typename T>
Matrix<T> as_matrix(device T* ptr, int rows, int cols, int row_stride) {
  return Matrix<T>(ptr, dextents<int32_t, 2>(cols, rows), array<int32_t, 2>{1, row_stride});
}

// ---------------------------------------------------------------------------------------
// Weight gradient. Threadgroup = one (BO x BC) block of dW for one tap and one slice of the
// reduction over grid positions; it writes fp32 partial sums (B * chunks, O, C, taps) that
// the host adds up, so results are deterministic.
//   tgid.x = tap * c_blocks + c_block,  tgid.y = o_block,  tgid.z = image * chunks + chunk
template <typename T, int BO, int BC, int NSG>
kernel void shifted_wgrad(
    device T* G [[buffer(0)]],
    device T* X [[buffer(1)]],
    device const int* shift [[buffer(2)]],
    device float* partial [[buffer(3)]],
    constant ShiftedParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int c_blocks = (p.c + BC - 1) / BC;
  const int t = int(tgid.x) / c_blocks;
  const int c0 = int(tgid.x) % c_blocks * BC;
  const int o0 = int(tgid.y) * BO;
  const int b = int(tgid.z) / p.chunks;
  const int q0 = int(tgid.z) % p.chunks * p.chunk_len;
  const int len = min(p.chunk_len, p.g_len - q0);

  // dW_t (O x C) += G (O x Q) * X_t (Q x C), restricted to this block and slice.
  auto g = as_matrix(G + (long(b) * p.o + o0) * p.g_len + q0, p.o - o0, len, p.g_len);
  auto x = as_matrix(X + (long(b) * p.x_len + q0 + shift[t]) * p.c + c0, len, p.c - c0, p.c);

  constexpr auto desc = matmul2d_descriptor(BO, BC, static_cast<int>(dynamic_extent));
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(g), decltype(x), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    acc[i] = 0.0f;
  op.run(g, x, acc);

  device float* out = partial + long(tgid.z) * p.o * p.c * p.taps;
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i))
      continue;
    auto idx = acc.get_multidimensional_index(i);  // (c, o) within the block
    const int c = c0 + int(idx[0]), o = o0 + int(idx[1]);
    if (c < p.c && o < p.o)
      out[(long(o) * p.c + c) * p.taps + t] = acc[i];
  }
}

// ---------------------------------------------------------------------------------------
// Forward. Threadgroup = one (BO x BQ) block of the output on the grid, accumulating every
// tap in registers.   tgid.x = q_block,  tgid.y = o_block,  tgid.z = image
template <typename T, int BO, int BQ, int NSG>
kernel void shifted_forward(
    device T* W [[buffer(0)]],
    device T* X [[buffer(1)]],
    device const int* shift [[buffer(2)]],
    device T* Y [[buffer(3)]],
    constant ShiftedParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int q0 = int(tgid.x) * BQ;
  const int o0 = int(tgid.y) * BO;
  const int b = int(tgid.z);

  // Y (O x Q) += W_t (O x C) * X_t (C x Q); X_t is stored (Q x C), so it enters transposed.
  // multiply_accumulate: each tap adds into the same registers (the default mode overwrites).
  constexpr auto desc = matmul2d_descriptor(BO, BQ, static_cast<int>(dynamic_extent), false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto w0 = as_matrix(W + o0 * p.c, p.o - o0, p.c, p.c);
  auto x0 = as_matrix(X + (long(b) * p.x_len + q0) * p.c, p.g_len - q0, p.c, p.c);
  auto acc = op.template get_destination_cooperative_tensor<decltype(w0), decltype(x0), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    acc[i] = 0.0f;
  for (int t = 0; t < p.taps; ++t) {
    auto w = as_matrix(W + (long(t) * p.o + o0) * p.c, p.o - o0, p.c, p.c);
    auto x = as_matrix(X + (long(b) * p.x_len + q0 + shift[t]) * p.c, p.g_len - q0, p.c, p.c);
    op.run(w, x, acc);
  }

  device T* out = Y + long(b) * p.o * p.g_len;
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i))
      continue;
    auto idx = acc.get_multidimensional_index(i);  // (q, o) within the block
    const int q = q0 + int(idx[0]), o = o0 + int(idx[1]);
    if (q < p.g_len && o < p.o)
      out[long(o) * p.g_len + q] = T(acc[i]);
  }
}

#define INSTANTIATE_WGRAD(DT, BO, BC, NSG)                                                    \
  template [[host_name("shifted_wgrad_" #DT "_" #BO "x" #BC "_" #NSG)]] kernel void            \
  shifted_wgrad<DT, BO, BC, NSG>(device DT*, device DT*, device const int*, device float*,     \
                                 constant ShiftedParams&, uint3);
#define INSTANTIATE_FORWARD(DT, BO, BQ, NSG)                                                  \
  template [[host_name("shifted_forward_" #DT "_" #BO "x" #BQ "_" #NSG)]] kernel void          \
  shifted_forward<DT, BO, BQ, NSG>(device DT*, device DT*, device const int*, device DT*,      \
                                   constant ShiftedParams&, uint3);

#define INSTANTIATE_ALL(DT)                                                         \
  INSTANTIATE_WGRAD(DT, 32, 32, 4) INSTANTIATE_WGRAD(DT, 64, 64, 4)                 \
  INSTANTIATE_WGRAD(DT, 32, 64, 4) INSTANTIATE_WGRAD(DT, 64, 32, 4)                 \
  INSTANTIATE_FORWARD(DT, 32, 64, 4) INSTANTIATE_FORWARD(DT, 64, 64, 4)             \
  INSTANTIATE_FORWARD(DT, 32, 128, 4) INSTANTIATE_FORWARD(DT, 64, 128, 4)

INSTANTIATE_ALL(float)
INSTANTIATE_ALL(half)
INSTANTIATE_ALL(bfloat)
