// Training-mode batch norm over (B, C, S) with S = prod(spatial), in three small kernels.
//
//   bn_stats         one pass over x: per (image, channel, chunk) Welford partials
//                    (count, mean, M2), merged within the threadgroup with Chan's formula;
//                    the host merges the partials of each channel the same way.
//   bn_affine        y = x * scale[c] + shift[c]        (forward: scale = w*invstd, shift = b - mean*scale)
//   bn_grad_sums     one pass over (g, x): per (image, channel, chunk) sums of g and g*(x - mean[c])
//   bn_affine2       dx = g * a[c] + x * b[c] + k[c]    (backward, coefficients from the sums)
//
// Statistics accumulate in fp32 for every input dtype. No variance reduction from the
// framework is used: PyTorch's MPS var/batch_norm is intermittently wrong on some Macs.
//
// Grid for the per-element kernels: x = position in S, y = image * C + channel.
// Grid for the reductions: x = chunk * 256 threads, y = image * C + channel.

#include <metal_stdlib>
using namespace metal;

constant constexpr int THREADS = 256;

struct Welford {
  float n, mean, m2;

  void add(float v) {
    n += 1.0f;
    const float d = v - mean;
    mean += d / n;
    m2 += d * (v - mean);
  }

  void merge(Welford o) {  // Chan et al.
    if (o.n == 0.0f)
      return;
    const float n_ab = n + o.n;
    const float d = o.mean - mean;
    mean += d * (o.n / n_ab);
    m2 += o.m2 + d * d * (n * o.n / n_ab);
    n = n_ab;
  }
};

inline Welford simd_merge(Welford w) {
  for (ushort off = 16; off > 0; off >>= 1) {
    Welford o{simd_shuffle_down(w.n, off), simd_shuffle_down(w.mean, off), simd_shuffle_down(w.m2, off)};
    w.merge(o);
  }
  return w;
}

template <typename T>
kernel void bn_stats(
    device const T* x [[buffer(0)]],
    device float* partial [[buffer(1)]],  // (B * C, chunks, 3)
    constant int& S [[buffer(2)]],
    constant int& chunk_len [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int chunk = int(tg.x), row = int(tg.y), chunks = (S + chunk_len - 1) / chunk_len;
  const int begin = chunk * chunk_len, end = min(begin + chunk_len, S);
  device const T* xr = x + long(row) * S;
  Welford w{0.0f, 0.0f, 0.0f};
  for (int i = begin + int(tid); i < end; i += THREADS)
    w.add(float(xr[i]));
  w = simd_merge(w);
  threadgroup float shared[3 * THREADS / 32];
  if (lane == 0) {
    shared[3 * sg] = w.n;
    shared[3 * sg + 1] = w.mean;
    shared[3 * sg + 2] = w.m2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    Welford t{0.0f, 0.0f, 0.0f};
    for (int k = 0; k < THREADS / 32; ++k)
      t.merge(Welford{shared[3 * k], shared[3 * k + 1], shared[3 * k + 2]});
    device float* out = partial + (long(row) * chunks + chunk) * 3;
    out[0] = t.n;
    out[1] = t.mean;
    out[2] = t.m2;
  }
}

template <typename T>
kernel void bn_grad_sums(
    device const T* g [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* mean [[buffer(2)]],  // (C)
    device float* partial [[buffer(3)]],     // (B * C, chunks, 2)
    constant int& S [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& chunk_len [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int chunk = int(tg.x), row = int(tg.y), chunks = (S + chunk_len - 1) / chunk_len;
  const int begin = chunk * chunk_len, end = min(begin + chunk_len, S);
  const float m = mean[row % C];
  device const T* gr = g + long(row) * S;
  device const T* xr = x + long(row) * S;
  float sg_sum = 0.0f, sgx_sum = 0.0f;
  for (int i = begin + int(tid); i < end; i += THREADS) {
    const float gv = float(gr[i]);
    sg_sum += gv;
    sgx_sum += gv * (float(xr[i]) - m);
  }
  sg_sum = simd_sum(sg_sum);
  sgx_sum = simd_sum(sgx_sum);
  threadgroup float shared[2 * THREADS / 32];
  if (lane == 0) {
    shared[2 * sg] = sg_sum;
    shared[2 * sg + 1] = sgx_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float a = 0.0f, b = 0.0f;
    for (int k = 0; k < THREADS / 32; ++k) {
      a += shared[2 * k];
      b += shared[2 * k + 1];
    }
    device float* out = partial + (long(row) * chunks + chunk) * 2;
    out[0] = a;
    out[1] = b;
  }
}

template <typename T>
kernel void bn_affine(
    device const T* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* shift [[buffer(2)]],
    device T* y [[buffer(3)]],
    constant int& S [[buffer(4)]],
    constant int& C [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]) {
  if (int(pos.x) >= S)
    return;
  const int c = int(pos.y) % C;
  const long i = long(pos.y) * S + pos.x;
  y[i] = T(float(x[i]) * scale[c] + shift[c]);
}

template <typename T>
kernel void bn_affine2(
    device const T* g [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* a [[buffer(2)]],
    device const float* b [[buffer(3)]],
    device const float* k [[buffer(4)]],
    device T* dx [[buffer(5)]],
    constant int& S [[buffer(6)]],
    constant int& C [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]) {
  if (int(pos.x) >= S)
    return;
  const int c = int(pos.y) % C;
  const long i = long(pos.y) * S + pos.x;
  dx[i] = T(float(g[i]) * a[c] + float(x[i]) * b[c] + k[c]);
}

// One thread per channel: merge the (image, chunk) partials and produce the forward's
// per-channel mean, biased variance, and affine coefficients (scale, shift).
kernel void bn_finalize_stats(
    device const float* partial [[buffer(0)]],  // (B * C, chunks, 3)
    device const float* weight [[buffer(1)]],   // (C), or ignored when has_affine == 0
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],            // (4, C): mean, var, scale, shift
    constant int& B [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& chunks [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant int& has_affine [[buffer(8)]],
    uint c [[thread_position_in_grid]]) {
  if (int(c) >= C)
    return;
  Welford w{0.0f, 0.0f, 0.0f};
  for (int b = 0; b < B; ++b)
    for (int k = 0; k < chunks; ++k) {
      device const float* p = partial + ((long(b) * C + c) * chunks + k) * 3;
      w.merge(Welford{p[0], p[1], p[2]});
    }
  const float var = w.m2 / w.n;
  const float invstd = rsqrt(var + eps);
  const float scale = has_affine ? invstd * weight[c] : invstd;
  out[c] = w.mean;
  out[C + c] = var;
  out[2 * C + c] = scale;
  out[3 * C + c] = (has_affine ? bias[c] : 0.0f) - w.mean * scale;
}

// One thread per channel: merge the backward partials into dx = g*a + x*b + k coefficients,
// plus the weight and bias gradients.
kernel void bn_finalize_grads(
    device const float* partial [[buffer(0)]],  // (B * C, chunks, 2): sums of g, g*(x-mean)
    device const float* stats [[buffer(1)]],    // (4, C) from bn_finalize_stats
    device float* out [[buffer(2)]],            // (5, C): a, b, k, dweight, dbias
    constant int& B [[buffer(3)]],
    constant int& C [[buffer(4)]],
    constant int& chunks [[buffer(5)]],
    constant float& n [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint c [[thread_position_in_grid]]) {
  if (int(c) >= C)
    return;
  float sum_g = 0.0f, sum_gxc = 0.0f;
  for (int b = 0; b < B; ++b)
    for (int k = 0; k < chunks; ++k) {
      device const float* p = partial + ((long(b) * C + c) * chunks + k) * 2;
      sum_g += p[0];
      sum_gxc += p[1];
    }
  const float mean = stats[c], invstd = rsqrt(stats[C + c] + eps), scale = stats[2 * C + c];
  const float mean_g = sum_g / n, mean_gxhat = sum_gxc * invstd / n;
  const float b_coef = -scale * invstd * mean_gxhat;
  out[c] = scale;
  out[C + c] = b_coef;
  out[2 * C + c] = -scale * mean_g - b_coef * mean;
  out[3 * C + c] = sum_gxc * invstd;
  out[4 * C + c] = sum_g;
}

#define INSTANTIATE_BN(DT)                                                                            \
  template [[host_name("bn_stats_" #DT)]] kernel void bn_stats<DT>(                                   \
      device const DT*, device float*, constant int&, constant int&, uint2, uint, uint, uint);          \
  template [[host_name("bn_grad_sums_" #DT)]] kernel void bn_grad_sums<DT>(                           \
      device const DT*, device const DT*, device const float*, device float*, constant int&,          \
      constant int&, constant int&, uint2, uint, uint, uint);                                         \
  template [[host_name("bn_affine_" #DT)]] kernel void bn_affine<DT>(                                 \
      device const DT*, device const float*, device const float*, device DT*, constant int&,          \
      constant int&, uint2);                                                                          \
  template [[host_name("bn_affine2_" #DT)]] kernel void bn_affine2<DT>(                               \
      device const DT*, device const DT*, device const float*, device const float*,                   \
      device const float*, device DT*, constant int&, constant int&, uint2);

INSTANTIATE_BN(float)
INSTANTIATE_BN(half)
INSTANTIATE_BN(bfloat)
