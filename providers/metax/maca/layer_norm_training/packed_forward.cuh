#pragma once

// One wave covers two rows. Quad component k in lane j owns partition
// 4*j+k of normalize's 128-way Welford tree. The shuffle distances map to
// original column distances 64,32,16,8,4. Finish distances 2 and 1 locally.
template <int Width>
__global__ void packed_forward(const BF *x, const BF *weight, const BF *bias, BF *out,
                               float *mean, float *rstd, float eps) {
  static_assert(Width % threads == 0 && threads == 4 * group && lanes == 2 * group);
  constexpr int items = Width / threads;
  const int row = blockIdx.x * 2 + threadIdx.x / group;
  const int col = (threadIdx.x % group) * 4;
  Quad values[items], gamma[items], beta[items];
  Pair p[4]{};
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int c = col + i * threads;
    values[i] = load_quad(x + row * Width + c);
    gamma[i] = load_quad(weight + c);
    beta[i] = load_quad(bias + c);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v = static_cast<float>(values[i].v[k]);
      const float delta = v - p[k].a;
      p[k].a += delta / (i + 1);
      p[k].b += delta * (v - p[k].a);
    }
  }
#pragma unroll
  for (int step = group / 2; step; step /= 2) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
      p[k] = merge(p[k], down(p[k], step), Width / (8 * step));
  }
  const auto lo = merge(p[0], p[2], Width / 4);
  const auto hi = merge(p[1], p[3], Width / 4);
  const auto m = merge(lo, hi, Width / 2);
  const float avg = __shfl_sync(~0ULL, m.a, 0, group);
  const float inv = rsqrtf(__shfl_sync(~0ULL, m.b, 0, group) / Width + eps);
  if (!col) {
    mean[row] = avg;
    rstd[row] = inv;
  }
#pragma unroll
  for (int i = 0; i < items; ++i)
    apply_quad(out + row * Width + col + i * threads, values[i], gamma[i], beta[i], avg, inv);
}
