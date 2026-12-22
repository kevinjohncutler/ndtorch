// 3x3x3 stride-1 convolution forward kernels that read and write PyTorch's NCDHW layout directly
// (no layout copies), for Apple GPUs without relying on the MPP tensor ops, plus the
// channels-last copy used by the MPP path (conv3d_forward.metal). Host side: ndtorch/conv.py,
// conv3d_forward_metal().
//
// conv3d_direct: for few input channels (the first layer of a network, C = 1 or 2, and narrow
// layers). Each thread computes R consecutive output positions along W for OB output channels:
// it loads one input row of R + 2 values per (c, kd, kh), then does R * OB fused multiply-adds per
// weight. Weights are uniform across the threadgroup (one output-channel block per group), so they
// are read through the constant address space and broadcast. Sum order is fixed
// (c, kd, kh, kw), accumulation in fp32, no atomics.

#include <metal_stdlib>
using namespace metal;

// Must match ndtorch/conv.py: conv3d_direct_metal().
struct DirectParams {
  int c, o;
  int d, h, w;
  int od, oh, ow;
  int pd, ph, pw;
  int w_tiles;  // ceil(ow / R)
};

template <typename T, int OB, int R>
kernel void conv3d_direct(
    device const T* x [[buffer(0)]],
    constant T* wts [[buffer(1)]],  // (O, C, 3, 3, 3)
    device T* y [[buffer(2)]],
    constant DirectParams& p [[buffer(3)]],
    constant T* bias [[buffer(4)]],
    constant int& has_bias [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int wt = int(gid.x) % p.w_tiles;
  const int oh = int(gid.x) / p.w_tiles;
  if (oh >= p.oh)
    return;
  const int o0 = int(gid.y) * OB;
  const int od = int(gid.z) % p.od;
  const int b = int(gid.z) / p.od;
  const int ow0 = wt * R;

  float acc[OB][R];
  for (int j = 0; j < OB; ++j)
    for (int r = 0; r < R; ++r)
      acc[j][r] = 0.0f;

  const long hw = long(p.h) * p.w;
  const int iw0 = ow0 - p.pw;
  for (int c = 0; c < p.c; ++c) {
    device const T* xc = x + (long(b) * p.c + c) * p.d * hw;
    for (int kd = 0; kd < 3; ++kd) {
      const int id = od - p.pd + kd;
      if (id < 0 || id >= p.d)
        continue;
      for (int kh = 0; kh < 3; ++kh) {
        const int ih = oh - p.ph + kh;
        if (ih < 0 || ih >= p.h)
          continue;
        device const T* row = xc + id * hw + long(ih) * p.w;
        float v[R + 2];
        for (int i = 0; i < R + 2; ++i) {
          const int iw = iw0 + i;
          v[i] = (iw >= 0 && iw < p.w) ? float(row[iw]) : 0.0f;
        }
        constant T* wk = wts + ((long(o0) * p.c + c) * 3 + kd) * 9 + kh * 3;
        const long wo = long(p.c) * 27;
        for (int j = 0; j < OB; ++j) {
          if (o0 + j >= p.o)
            break;
          for (int kw = 0; kw < 3; ++kw) {
            const float wv = float(wk[j * wo + kw]);
            for (int r = 0; r < R; ++r)
              acc[j][r] = fma(wv, v[r + kw], acc[j][r]);
          }
        }
      }
    }
  }

  const long ohw = long(p.oh) * p.ow;
  for (int j = 0; j < OB; ++j) {
    const int o = o0 + j;
    if (o >= p.o)
      break;
    const float bv = has_bias ? float(bias[o]) : 0.0f;
    device T* yo = y + ((long(b) * p.o + o) * p.od + od) * ohw + long(oh) * p.ow + ow0;
    for (int r = 0; r < R; ++r)
      if (ow0 + r < p.ow)
        yo[r] = T(acc[j][r] + bv);
  }
}

#define DIRECT(DT, OB, R)                                                                          \
  template [[host_name("conv3d_direct_" #DT "_" #OB "_" #R)]] kernel void conv3d_direct<DT, OB, R>( \
      device const DT*, constant DT*, device DT*, constant DirectParams&, constant DT*, constant int&, uint3);

// Must match ndtorch/conv.py: DIRECT_TILES.
#define DIRECT_ALL(DT) DIRECT(DT, 4, 4) DIRECT(DT, 4, 2) DIRECT(DT, 8, 4)

DIRECT_ALL(float)
DIRECT_ALL(half)

// ---------------------------------------------------------------------------------------
// conv3d_smm: implicit GEMM on simdgroup_matrix 8x8 (the path for chips without matrix units,
// which is where the MPP ops are emulated). A threadgroup owns BO output channels by a TH x TW
// patch of one output depth plane (BQ = TH * TW positions). For each chunk of 8 input channels
// it stages the zero-padded input halo (3 depths x (TH + 2) rows x (TW + 2) columns) in
// threadgroup memory, in fp32, straight from NCDHW; then every one of the 27 taps is an 8x8x8
// matrix product per block: A = weights (8 o x 8 c) from the cached (27, Op, Cp) fp32 copy, B =
// the halo shifted by the tap (8 c x 8 consecutive w). Simdgroups are laid out WO x WQ; each owns
// SO x SQ accumulator blocks. Results go through threadgroup memory to NCDHW with bounds checks.
// Fixed order (channel chunk, tap), fp32 accumulation, no atomics.
struct SmmParams {
  int c, o;
  int d, h, w;
  int od, oh, ow;
  int pd, ph, pw;
  int cp, op;    // padded channel counts of the cached weights
  int w_tiles;   // ceil(ow / TW)
  int h_tiles;   // ceil(oh / TH)
};

template <typename T, int WO, int WQ, int SO, int SQ, int TW, int CK>
kernel void conv3d_smm(
    device const T* x [[buffer(0)]],
    device const float* wts [[buffer(1)]],  // (27, Op, Cp)
    device T* y [[buffer(2)]],
    constant SmmParams& p [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    constant int& has_bias [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int NT = WO * WQ * 32;
  constexpr int BO = WO * SO * 8, BQ = WQ * SQ * 8;
  constexpr int TH = BQ / TW, WB = TW / 8;  // rows per tile, 8-wide column blocks per row
  constexpr int WP = TW + 2, RP = TH + 2;
  constexpr int PLANE = 3 * RP * WP;  // halo elements per channel
  constexpr int HALO = CK * PLANE;
  threadgroup float smem[HALO];

  const int o0 = int(tgid.x) * BO;
  const int ow0 = (int(tgid.y) % p.w_tiles) * TW;
  const int oh0 = (int(tgid.y) / p.w_tiles) * TH;
  const int od = int(tgid.z) % p.od;
  const int b = int(tgid.z) / p.od;
  const int sg_o = int(sg) / WQ, sg_q = int(sg) % WQ;

  simdgroup_float8x8 acc[SO][SQ];
  for (int i = 0; i < SO; ++i)
    for (int j = 0; j < SQ; ++j)
      acc[i][j] = simdgroup_float8x8(0.0f);

  const long hw = long(p.h) * p.w;
  const int id0 = od - p.pd, ih0 = oh0 - p.ph, iw0 = ow0 - p.pw;
  for (int c0 = 0; c0 < p.c; c0 += CK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < HALO; i += NT) {
      const int wi = i % WP, r = (i / WP) % RP, kd = (i / (WP * RP)) % 3, c = i / PLANE;
      const int cc = c0 + c, id = id0 + kd, ih = ih0 + r, iw = iw0 + wi;
      float v = 0.0f;
      if (cc < p.c && id >= 0 && id < p.d && ih >= 0 && ih < p.h && iw >= 0 && iw < p.w)
        v = float(x[((long(b) * p.c + cc) * p.d + id) * hw + long(ih) * p.w + iw]);
      smem[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int t = 0; t < 27; ++t) {
      const int kd = t / 9, kh = (t / 3) % 3, kw = t % 3;
      for (int k8 = 0; k8 < CK; k8 += 8) {
        simdgroup_float8x8 a[SO], bm[SQ];
        device const float* wt = wts + (long(t) * p.op + o0 + sg_o * SO * 8) * p.cp + c0 + k8;
        for (int i = 0; i < SO; ++i)
          simdgroup_load(a[i], wt + long(i) * 8 * p.cp, p.cp);
        for (int j = 0; j < SQ; ++j) {
          const int qb = sg_q * SQ + j;  // 8-wide block of positions
          const int r = qb / WB, wb = qb % WB;
          simdgroup_load(bm[j], smem + k8 * PLANE + (kd * RP + r + kh) * WP + wb * 8 + kw, PLANE);
        }
        for (int i = 0; i < SO; ++i)
          for (int j = 0; j < SQ; ++j)
            simdgroup_multiply_accumulate(acc[i][j], a[i], bm[j], acc[i][j]);
      }
    }
  }

  // Each lane holds 2 adjacent elements of every 8x8 block, at (row fm, columns fn and fn + 1);
  // this lane map is the one MLX's steel kernels use (BaseMMAFrag::get_coord).
  const int lane = int(tid) % 32, qid = lane / 4;
  const int fm = (qid & 4) + (lane / 2) % 4, fn = (qid & 2) * 2 + (lane % 2) * 2;
  const long ohw = long(p.oh) * p.ow;
  for (int i = 0; i < SO; ++i) {
    const int o = o0 + (sg_o * SO + i) * 8 + fm;
    if (o >= p.o)
      continue;
    const float bv = has_bias ? float(bias[o]) : 0.0f;
    device T* yo = y + ((long(b) * p.o + o) * p.od + od) * ohw;
    for (int j = 0; j < SQ; ++j) {
      const int qb = sg_q * SQ + j;
      const int oh = oh0 + qb / WB, ow = ow0 + (qb % WB) * 8 + fn;
      if (oh >= p.oh)
        continue;
      thread auto& e = acc[i][j].thread_elements();
      if (ow < p.ow)
        yo[long(oh) * p.ow + ow] = T(e[0] + bv);
      if (ow + 1 < p.ow)
        yo[long(oh) * p.ow + ow + 1] = T(e[1] + bv);
    }
  }
}

#define SMM1(DT, WO, WQ, SO, SQ, TW, CK)                                                              \
  template [[host_name("conv3d_smm_" #DT "_" #WO #WQ #SO #SQ "_" #TW "_" #CK)]] kernel void            \
  conv3d_smm<DT, WO, WQ, SO, SQ, TW, CK>(device const DT*, device const float*, device DT*, constant SmmParams&, \
                                     device const DT*, constant int&, uint3, uint, uint);

// Must match ndtorch/conv.py: SMM_TILES ("{WO}{WQ}{SO}{SQ}_{TW}_{CK}").
#define SMM_ALL(DT)                                                                              \
  SMM1(DT, 2, 2, 2, 4, 16, 8) SMM1(DT, 1, 4, 2, 2, 16, 8) SMM1(DT, 1, 4, 4, 2, 16, 8)              \
  SMM1(DT, 2, 2, 2, 4, 32, 8) SMM1(DT, 1, 4, 2, 2, 32, 8)

SMM_ALL(float)
SMM_ALL(half)

// ---------------------------------------------------------------------------------------
// (B, C, S) -> (B, S, C): channels-last copy for the MPP path, a 32 x 32 tile through
// threadgroup memory so both the read and the write are coalesced.  threads (32, 8, 1),
// tgid.x = S tile, tgid.y = C tile, tgid.z = image.
template <typename T>
kernel void to_channels_last(
    device const T* x [[buffer(0)]],
    device T* y [[buffer(1)]],
    constant int2& cs [[buffer(2)]],  // (C, S)
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
  threadgroup T tile[32][33];
  const int C = cs.x, S = cs.y;
  const int s0 = int(tgid.x) * 32, c0 = int(tgid.y) * 32;
  device const T* xb = x + long(tgid.z) * C * S;
  device T* yb = y + long(tgid.z) * C * S;
  for (int r = int(tid.y); r < 32; r += 8) {
    const int c = c0 + r, s = s0 + int(tid.x);
    if (c < C && s < S)
      tile[r][tid.x] = xb[long(c) * S + s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = int(tid.y); r < 32; r += 8) {
    const int s = s0 + r, c = c0 + int(tid.x);
    if (c < C && s < S)
      yb[long(s) * C + c] = tile[tid.x][r];
  }
}

template [[host_name("to_channels_last_float")]] kernel void to_channels_last<float>(
    device const float*, device float*, constant int2&, uint3, uint3);
template [[host_name("to_channels_last_half")]] kernel void to_channels_last<half>(
    device const half*, device half*, constant int2&, uint3, uint3);
