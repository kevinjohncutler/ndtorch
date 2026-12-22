// 3D convolution forward, kernel 3x3x3, stride 1, dilation 1, on the Metal Performance Primitives
// convolution2d op (Metal 4 tensor ops). This is PyTorch's own algorithm (conv3d_mpp in
// aten/src/ATen/native/mps/kernels/Convolution.metal, v2.14): a threadgroup owns a BO x BW x BH
// block of the output in one (image, output depth) plane and runs one 2D convolution per
// kernel-depth tap, all accumulating into one fp32 cooperative tensor, then stores once.
//
// Activations must be NDHWC (channels contiguous). Measured on the M1 Ultra, macOS 27.0: a
// strided view of an NCDHW tensor (channel stride D*H*W, width stride 1) is accepted by the
// compiler but gives wrong results, and so does a cooperative-tensor store into a strided NCDHW
// view; so the host makes a channels-last copy (to_channels_last in conv3d_direct.metal) and the
// result is stored element by element into NCDHW. Weights are DHWIO, cached by the host.
//
// Padding in H and W is the op's own bounds handling (set_offsets with a negative origin);
// padding in D is handled by skipping the tap. Fixed order: depth taps in order, the op's own
// reduction inside each tap, no atomics.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Must match ndtorch/conv.py: conv3d_mpp_metal().
struct Conv3dParams {
  int c, o;            // input, output channels
  int d, h, w;         // input size
  int od, oh, ow;      // output size
  int pd, ph, pw;      // padding
  int kd;              // kernel depth
  int h_tiles;         // ceil(oh / BH)
};

template <typename T>
using T4 = tensor<device T, dextents<int32_t, 4>, tensor_inline>;

template <typename T, int BO, int BW, int BH, int NSG, int KH, int KW, bool RELAXED, bool HAS_BIAS>
kernel void conv3d_mpp(
    device T* x [[buffer(0)]],  // NDHWC
    device T* wts [[buffer(1)]],  // DHWIO
    device T* y [[buffer(2)]],  // NCDHW
    constant Conv3dParams& p [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int o0 = int(tgid.x) * BO;
  const int w0 = int(tgid.y) * BW;
  int zi = int(tgid.z);
  const int h0 = (zi % p.h_tiles) * BH;
  zi /= p.h_tiles;
  const int od = zi % p.od;
  const int b = zi / p.od;

  const long plane = long(p.h) * p.w * p.c;
  auto act = [&](int di) {
    return T4<T>(x + (long(b) * p.d + di) * plane, dextents<int32_t, 4>(p.c, p.w, p.h, 1));
  };
  // DHWIO weights, innermost first: (O, C, KW, KH * KD); depth tap kd starts at row kd * KH.
  T4<T> wt(wts, dextents<int32_t, 4>(p.o, p.c, KW, KH * p.kd));

  constexpr auto desc = convolution2d_descriptor(
      int4(BO, BW, BH, 1), int4(static_cast<int>(dynamic_extent), 16384, 16384, 1), int2(KW, KH),
      convolution2d_activation_layout::nhwc, convolution2d_weights_layout::hwio, int2(1, 1), int2(1, 1), 1,
      RELAXED, convolution2d_descriptor::mode::multiply_accumulate);
  convolution2d<desc, execution_simdgroups<NSG>> op;
  // MPP centers the window at ceil((K - 1) / 2) (measured by PyTorch; dilation 1 here).
  op.set_offsets(int2(w0 - p.pw + KW / 2, h0 - p.ph + KH / 2));

  auto a0 = act(0).slice(0, 0, 0, 0);
  auto m0 = wt.slice(o0, 0, 0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(m0), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    acc[i] = 0.0f;
  for (int kd = 0; kd < p.kd; ++kd) {
    const int di = od - p.pd + kd;
    if (di < 0 || di >= p.d)
      continue;
    auto a = act(di).slice(0, 0, 0, 0);  // run() takes lvalues
    auto m = wt.slice(o0, 0, 0, kd * KH);
    op.run(a, m, acc);
  }

  const long ohw = long(p.oh) * p.ow;
  device T* yp = y + (long(b) * p.o * p.od + od) * ohw;  // NCDHW plane (b, :, od)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i))
      continue;
    auto idx = acc.get_multidimensional_index(i);  // (o, w, h, n) within the tile
    const int o = o0 + int(idx[0]), xx = w0 + int(idx[1]), yy = h0 + int(idx[2]);
    if (o >= p.o || xx >= p.ow || yy >= p.oh)
      continue;
    float v = acc[i];
    if constexpr (HAS_BIAS)
      v += float(bias[o]);
    yp[long(o) * p.od * ohw + long(yy) * p.ow + xx] = T(v);
  }
}

#define CONV3D_ONE(DT, RELAXED, BO, BW, BH, NSG, LB, HAS_BIAS)                                    \
  template [[host_name("conv3d_mpp_" #DT "_" #BO "x" #BW "x" #BH "_" #NSG "_" #LB)]] kernel void   \
  conv3d_mpp<DT, BO, BW, BH, NSG, 3, 3, RELAXED, HAS_BIAS>(device DT*, device DT*, device DT*,     \
                                                          constant Conv3dParams&, device const DT*, uint3);

#define CONV3D_BIAS(DT, RELAXED, BO, BW, BH, NSG)            \
  CONV3D_ONE(DT, RELAXED, BO, BW, BH, NSG, bias, true)        \
  CONV3D_ONE(DT, RELAXED, BO, BW, BH, NSG, nobias, false)

// Must match ndtorch/conv.py: MPP_TILES.
#define CONV3D_TILES(DT, RELAXED)        \
  CONV3D_BIAS(DT, RELAXED, 32, 8, 8, 2)   \
  CONV3D_BIAS(DT, RELAXED, 32, 16, 8, 4)  \
  CONV3D_BIAS(DT, RELAXED, 16, 16, 8, 2)  \
  CONV3D_BIAS(DT, RELAXED, 64, 8, 8, 2)   \
  CONV3D_BIAS(DT, RELAXED, 8, 32, 8, 2)

// relaxed_precision for half only, as PyTorch does; fp32 stays strict.
CONV3D_TILES(float, false)
CONV3D_TILES(half, true)
