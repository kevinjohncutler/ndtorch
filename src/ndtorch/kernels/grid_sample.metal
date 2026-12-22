// N-dimensional grid_sample (1 to 4 spatial dims), forward and backward, with the semantics of
// torch.nn.functional.grid_sample: normalized coordinates listed innermost dimension first,
// modes bilinear (multilinear) / nearest, padding zeros / border / reflection, align_corners.
//
// One thread per (image, sample). The backward scatters the input gradient with float atomics
// (as PyTorch's own grid_sample backward does) and writes the grid gradient per sample.
//
// Layouts: input (B, C, P) with P = prod(size); grid (B, Q, ND); output (B, C, Q).

#include <metal_atomic>
#include <metal_stdlib>
using namespace metal;

#define MAX_DIMS 4

// Must match ndtorch/sample.py: _metal_params().
struct SampleParams {
  int batch;
  int channels;
  int samples;  // Q per image
  int mode;     // 0 bilinear, 1 nearest
  int padding;  // 0 zeros, 1 border, 2 reflection
  int align_corners;
  int size[MAX_DIMS];  // outermost first
};

// Pixel coordinate along one dim from a normalized one, with the padding mode applied.
// d_coord returns d(pixel)/d(normalized), including the clamp / reflection factor.
inline float source_coord(float g, int size, constant SampleParams& p, thread float& d_coord) {
  float c, scale;
  if (p.align_corners) {
    scale = 0.5f * (size - 1);
    c = (g + 1.0f) * scale;
  } else {
    scale = 0.5f * size;
    c = ((g + 1.0f) * size - 1.0f) * 0.5f;
  }
  d_coord = scale;
  if (p.padding == 1) {  // border: clamp, zero gradient outside
    if (c <= 0.0f || c >= size - 1.0f)
      d_coord = 0.0f;
    c = clamp(c, 0.0f, float(size - 1));
  } else if (p.padding == 2) {  // reflection about the edges (or the edge centers)
    const float lo = p.align_corners ? 0.0f : -0.5f;
    const float span = p.align_corners ? float(size - 1) : float(size);
    if (span <= 0.0f) {
      d_coord = 0.0f;
      return 0.0f;
    }
    float r = c - lo;
    float sign = 1.0f;
    if (r < 0.0f) {
      r = -r;
      sign = -sign;
    }
    const float flips = floor(r / span);
    const float extra = r - flips * span;
    if (fmod(flips, 2.0f) == 0.0f) {
      c = extra + lo;
    } else {
      c = span - extra + lo;
      sign = -sign;
    }
    d_coord *= sign;
    if (c <= 0.0f || c >= size - 1.0f)
      d_coord = (c < 0.0f || c > size - 1.0f) ? 0.0f : d_coord;
    c = clamp(c, 0.0f, float(size - 1));
  }
  return c;
}

// The 2^ND corners (bilinear) or the single nearest point of one sample.
template <int ND>
struct Stencil {
  static constexpr constant int CORNERS = 1 << ND;
  int index[CORNERS];      // flat input index (clamped)
  float weight[CORNERS];   // interpolation weight, 0 where the corner is outside
  bool inside[CORNERS];    // corner lies inside the input (outside corners contribute nothing)
  float frac[ND];
  float d_coord[ND];
  int count;

  Stencil(device const float* g, constant SampleParams& p) {
    float coord[ND];
    for (int d = 0; d < ND; ++d)  // grid lists the innermost dim first
      coord[d] = source_coord(g[ND - 1 - d], p.size[d], p, d_coord[d]);
    int stride[ND];
    int s = 1;
    for (int d = ND - 1; d >= 0; --d) {
      stride[d] = s;
      s *= p.size[d];
    }
    if (p.mode == 1) {  // nearest: round half to even, like grid_sample
      count = 1;
      bool inside = true;
      int idx = 0;
      for (int d = 0; d < ND; ++d) {
        const float r = rint(coord[d]);
        inside = inside && r >= 0.0f && r <= p.size[d] - 1.0f;
        idx += clamp(int(r), 0, p.size[d] - 1) * stride[d];
        frac[d] = 0.0f;
      }
      index[0] = idx;
      weight[0] = inside ? 1.0f : 0.0f;
      this->inside[0] = inside;
      return;
    }
    count = CORNERS;
    int lower[ND];
    for (int d = 0; d < ND; ++d) {
      const float l = floor(coord[d]);
      lower[d] = int(l);
      frac[d] = coord[d] - l;
    }
    for (int k = 0; k < CORNERS; ++k) {
      float w = 1.0f;
      int idx = 0;
      bool in = true;
      for (int d = 0; d < ND; ++d) {
        const int bit = (k >> (ND - 1 - d)) & 1;
        const int i = lower[d] + bit;
        w *= bit ? frac[d] : 1.0f - frac[d];
        in = in && i >= 0 && i <= p.size[d] - 1;
        idx += clamp(i, 0, p.size[d] - 1) * stride[d];
      }
      index[k] = idx;
      inside[k] = in;
      weight[k] = in ? w : 0.0f;
    }
  }

  // d(weight[k]) / d(frac[d]) for a corner that is inside
  float weight_grad(int k, int d) const {
    float w = 1.0f;
    for (int e = 0; e < ND; ++e) {
      const int bit = (k >> (ND - 1 - e)) & 1;
      w *= (e == d) ? (bit ? 1.0f : -1.0f) : (bit ? frac[e] : 1.0f - frac[e]);
    }
    return w;
  }
};

template <typename T, int ND>
kernel void grid_sample_forward(
    device const T* input [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant SampleParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int q = int(tid.x), b = int(tid.y);
  if (q >= p.samples)
    return;
  int P = 1;
  for (int d = 0; d < ND; ++d)
    P *= p.size[d];
  const Stencil<ND> st(grid + (long(b) * p.samples + q) * ND, p);
  for (int c = 0; c < p.channels; ++c) {
    device const T* x = input + (long(b) * p.channels + c) * P;
    float v = 0.0f;
    for (int k = 0; k < st.count; ++k)
      v += st.weight[k] * float(x[st.index[k]]);
    output[(long(b) * p.channels + c) * p.samples + q] = T(v);
  }
}

template <typename T, int ND>
kernel void grid_sample_backward(
    device const T* input [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device const T* grad_out [[buffer(2)]],
    device atomic_float* grad_input [[buffer(3)]],  // fp32 accumulator, (B, C, P)
    device float* grad_grid [[buffer(4)]],          // (B, Q, ND)
    constant SampleParams& p [[buffer(5)]],
    constant int& want_grid [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]]) {
  const int q = int(tid.x), b = int(tid.y);
  if (q >= p.samples)
    return;
  int P = 1;
  for (int d = 0; d < ND; ++d)
    P *= p.size[d];
  const Stencil<ND> st(grid + (long(b) * p.samples + q) * ND, p);
  float dcoord[ND];
  for (int d = 0; d < ND; ++d)
    dcoord[d] = 0.0f;
  for (int c = 0; c < p.channels; ++c) {
    const float g = float(grad_out[(long(b) * p.channels + c) * p.samples + q]);
    const long base = (long(b) * p.channels + c) * P;
    for (int k = 0; k < st.count; ++k) {
      if (!st.inside[k])
        continue;
      if (g != 0.0f && st.weight[k] != 0.0f)
        atomic_fetch_add_explicit(&grad_input[base + st.index[k]], st.weight[k] * g, memory_order_relaxed);
      if (want_grid && p.mode == 0) {
        const float gv = g * float(input[base + st.index[k]]);
        for (int d = 0; d < ND; ++d)
          dcoord[d] += gv * st.weight_grad(k, d);
      }
    }
  }
  if (want_grid) {
    device float* gg = grad_grid + (long(b) * p.samples + q) * ND;
    for (int d = 0; d < ND; ++d)  // back to the grid's innermost-first order
      gg[ND - 1 - d] = p.mode == 0 ? dcoord[d] * st.d_coord[d] : 0.0f;
  }
}

#define INSTANTIATE_SAMPLE(DT, ND)                                                                   \
  template [[host_name("grid_sample_forward_" #DT "_" #ND "d")]] kernel void                          \
  grid_sample_forward<DT, ND>(device const DT*, device const float*, device DT*,                      \
                              constant SampleParams&, uint2);                                         \
  template [[host_name("grid_sample_backward_" #DT "_" #ND "d")]] kernel void                         \
  grid_sample_backward<DT, ND>(device const DT*, device const float*, device const DT*,               \
                               device atomic_float*, device float*, constant SampleParams&,           \
                               constant int&, uint2);

#define INSTANTIATE_SAMPLE_DIMS(DT) \
  INSTANTIATE_SAMPLE(DT, 1) INSTANTIATE_SAMPLE(DT, 2) INSTANTIATE_SAMPLE(DT, 3) INSTANTIATE_SAMPLE(DT, 4)

INSTANTIATE_SAMPLE_DIMS(float)
INSTANTIATE_SAMPLE_DIMS(half)
INSTANTIATE_SAMPLE_DIMS(bfloat)
