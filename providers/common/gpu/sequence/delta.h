#pragma once
#include "state.h"

namespace {
constexpr unsigned lanes = 128;
__device__ inline float block_sum(float x, float *tmp) {
  const unsigned lane = threadIdx.x;
  tmp[lane] = x;
  __syncthreads();
  for (unsigned n = lanes / 2; n; n >>= 1) {
    if (lane < n) tmp[lane] += tmp[lane + n];
    __syncthreads();
  }
  const float result = tmp[0];
  __syncthreads();
  return result;
}

// A block owns one (request, value head, value channel). Retain the working
// row in FP32 across every token, rounding only at observable stores.
__global__ void delta_scan(StatePool slots, Floating q, Floating k, Floating v,
                           Floating g, Floating beta, Floating out, bool normalize) {
  __shared__ float tmp[lanes];
  const Size keys = q.sizes[2], heads = v.sizes[2], dk = q.sizes[3], dv = v.sizes[3];
  const Size j = threadIdx.x;
  for (Size row = blockIdx.x; row < slots.requests * heads * dv; row += gridDim.x) {
    Size src, dst, begin, end;
    if (!slots.resolve(row / (heads * dv), src, dst, begin, end)) continue;
    const Size head = row / dv % heads, key = head / (heads / keys);
    const Size offset = (row % (heads * dv)) * dk + j;
    float s = j < dk ? slots.state.read(src * heads * dv * dk + offset) : 0;
    for (Size t = begin; t < end; ++t) {
      const Size p = (t * keys + key) * dk + j;
      const Size h = t * heads + head, ix = h * dv + row % dv;
      float a = j < dk ? q.read(p) : 0, b = j < dk ? k.read(p) : 0;
      if (normalize) {
        a /= sqrtf(block_sum(a * a, tmp) + 1.e-6f);
        b /= sqrtf(block_sum(b * b, tmp) + 1.e-6f);
      }
      s *= expf(g.read(h));
      const float dot = block_sum(s * b, tmp);
      // The subsequent reduction is a barrier before lane 0 writes a possible V alias.
      s += beta.read(h) * (v.read(ix) - dot) * b;
      const float output = block_sum(s * a, tmp);
      if (!j) out.write(ix, output / sqrtf(float(dk)));
    }
    if (j < dk) slots.destination.write(dst * heads * dv * dk + offset, s);
  }
}

template<class C> struct DeltaBase : RoutedKernel<C> {
  static Support supports(const Context &ctx, const typename C::Args &a, const typename C::Attrs &v) {
    if (a.q.size(3) > lanes) return Support::No("delta scan supports key dimensions <= 128");
    return RoutedKernel<C>::supports(ctx, a, v);
  }
  void run(const Context &ctx, const typename C::Args &a, const typename C::Attrs &v, IndexView cu) {
    const auto slots = pool(a.q, a.initial_state, a.final_state, cu,
                            IndexView(a.initial_state_indices), IndexView(a.final_state_indices));
    const Size rows = slots.requests * a.v.size(2) * a.v.size(3);
    if (!rows) return;
    delta_scan<<<unsigned(std::min<Size>(rows, 65535)), lanes, 0, static_cast<Stream>(ctx.stream)>>>(
        slots, Floating(a.q), Floating(a.k), Floating(a.v), Floating(a.g), Floating(a.beta),
        Floating(a.out), v.use_qk_l2norm);
    check_launch();
  }
};
} // namespace
