// The two passes of ndtorch/fused.py over channels-first data (B, C, Z, Y, X); 2D has Z = 1.
//
//   norm_relu_pad   y = pad(relu(x * scale[c] + shift[c]))
//   fold_relu       its adjoint: every element of the gradient g that is a copy of x[i], summed, where the ReLU let x[i] through
//
// Grid: x = position in the output's volume, y = image * C + channel. Sums are formed in fp32 in a fixed order.

#include <metal_stdlib>
using namespace metal;

struct Shape {
  int C, Z, Y, X, PZ, PY, PX;  // channels, unpadded size, padding on each side
};

inline int mirror(int p, int n) {
  p = abs(p);
  return p >= n ? 2 * (n - 1) - p : p;
}

template <typename T>
kernel void norm_relu_pad(
    device const T* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* shift [[buffer(2)]],
    device T* y [[buffer(3)]],
    constant Shape& s [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]) {
  const int H = s.Y + 2 * s.PY, W = s.X + 2 * s.PX, i = int(at.x), row = int(at.y), c = row % s.C;
  const int px = mirror(i % W - s.PX, s.X), py = mirror(i / W % H - s.PY, s.Y), pz = mirror(i / (W * H) - s.PZ, s.Z);
  const float v = float(x[((long(row) * s.Z + pz) * s.Y + py) * s.X + px]) * scale[c] + shift[c];
  y[long(row) * ((s.Z + 2 * s.PZ) * H * W) + i] = T(max(v, 0.0f));
}

// The padded positions that hold index p of an axis: itself, and its mirror images beyond the lower and upper border.
struct Copies {
  int at[3], n = 0;

  Copies(int p, int size, int pad) {
    at[n++] = p + pad;
    if (p >= 1 && p <= pad)
      at[n++] = pad - p;
    if (p <= size - 2 && p >= size - 1 - pad)
      at[n++] = 2 * (size - 1) - p + pad;
  }
};

template <typename T>
kernel void fold_relu(
    device const T* g [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const float* shift [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant Shape& s [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
  const int D = s.Z + 2 * s.PZ, H = s.Y + 2 * s.PY, W = s.X + 2 * s.PX;
  const int i = int(at.x), row = int(at.y), c = row % s.C;
  const long j = long(row) * (s.Z * s.Y * s.X) + i;
  float sum = 0.0f;
  if (float(x[j]) * scale[c] + shift[c] > 0.0f) {
    const Copies cx(i % s.X, s.X, s.PX), cy(i / s.X % s.Y, s.Y, s.PY), cz(i / (s.X * s.Y), s.Z, s.PZ);
    for (int a = 0; a < cz.n; a++)
      for (int b = 0; b < cy.n; b++)
        for (int d = 0; d < cx.n; d++)
          sum += float(g[((long(row) * D + cz.at[a]) * H + cy.at[b]) * W + cx.at[d]]);
  }
  out[j] = T(sum);
}

#define KERNELS(name, T)                                                                 \
  template [[host_name("norm_relu_pad_" #name)]] kernel void norm_relu_pad<T>(           \
      device const T*, device const float*, device const float*, device T*,              \
      constant Shape&, uint2);                                                           \
  template [[host_name("fold_relu_" #name)]] kernel void fold_relu<T>(                   \
      device const T*, device const T*, device const float*, device const float*,        \
      device T*, constant Shape&, uint2);

KERNELS(float, float)
KERNELS(half, half)
