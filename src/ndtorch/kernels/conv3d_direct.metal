// 3x3x3 stride-1 convolution forward for few input channels (the first layer of a network), reading and writing
// PyTorch's NCDHW layout directly. Host side: ndtorch/conv.py, forward_direct_metal().
//
// Each thread computes R consecutive output positions along W for OB output channels:
// it loads one input row of R + 2 values per (c, kd, kh), then does R * OB fused multiply-adds per
// weight. Weights are uniform across the threadgroup (one output-channel block per group), so they
// are read through the constant address space and broadcast. Sum order is fixed
// (c, kd, kh, kw), accumulation in fp32, no atomics.

#include <metal_stdlib>
using namespace metal;

// Must match ndtorch/conv.py: forward_direct_metal().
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

#define DIRECT(DT)                                                                          \
  template [[host_name("conv3d_direct_" #DT)]] kernel void conv3d_direct<DT, 4, 4>(         \
      device const DT*, constant DT*, device DT*, constant DirectParams&, constant DT*, constant int&, uint3);

DIRECT(float)
DIRECT(half)
