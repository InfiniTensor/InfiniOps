#include "adam.h"
#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include "../gpu/bfloat16.h"
#include <cmath>
#include <stdexcept>

namespace infini::ops::aten_ops::dtk {
namespace {
constexpr unsigned threads = 256, items = 4, tile = threads * items;
static_assert(sizeof(AdamTiles) < 4000);

struct Coefficients {
  float lr, decay, alpha, beta2, weight, log1, log2, eps;
};

// A stream boundary makes the new independent step visible to every tile
// without a global barrier, temporary allocation or host readback.
__global__ void advance_steps(AdamTiles batch, int count) {
  if (threadIdx.x < unsigned(count)) ++*batch.shards[threadIdx.x].step;
}

// Match the staged FP32 foreach update, including the intermediate
// roundings between separate kernels and the final BF16 conversion.
__global__ void update_tiles(AdamTiles batch, int count, Coefficients c) {
#pragma clang fp contract(off)
  int lo = 0, hi = count;
  while (lo + 1 < hi) {
    int mid = (lo + hi) / 2;
    if (batch.offsets[mid] <= blockIdx.x) lo = mid;
    else hi = mid;
  }
  const auto s = batch.shards[lo];
  const unsigned start = (blockIdx.x - batch.offsets[lo]) * tile + threadIdx.x;
  const float t = float(*s.step);
  const float rate = -c.lr * (1.f / -expm1f(t * c.log1));
  // DTK rsqrtf can differ by one ulp from ATen rsqrt_. Compute only
  // this tile-uniform reciprocal square root in double before rounding.
  const float scale = float(1. / sqrt(double(-expm1f(t * c.log2))));
#pragma unroll
  for (unsigned k = 0; k < items; ++k) {
    const unsigned i = start + threads * k;
    if (i >= unsigned(s.n)) continue;
    const float g = gpu::widen(static_cast<const gpu::Bits *>(s.grad)[i]);
    const float prev = s.m[i];
    const float m = c.alpha < .5f ? fmaf(c.alpha, g - prev, prev)
                                  : fmaf(c.alpha - 1.f, g - prev, g);
    const float v = fmaf(c.weight, g * g, c.beta2 * s.v[i]);
    const float denom = sqrtf(v) * scale + c.eps;
    // foreach_addcmul(master, m, denom) rounds the product before addition.
    const float value = s.master[i] * c.decay + m * ((1.f / denom) * rate);
    s.m[i] = m;
    s.v[i] = v;
    s.master[i] = value;
    static_cast<gpu::Bits *>(s.param)[i] = gpu::narrow(value);
  }
}

void check_launch() {
  const auto status = hipGetLastError();
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
} // namespace

void adam(AdamTiles batch, int count, double lr, double wd, double beta1,
          double beta2, double eps) {
  auto log_beta = [](double beta) { return beta == 0. ? -INFINITY : float(std::log(beta)); };
  const Coefficients c{float(lr), float(1. - lr * wd), float(1. - beta1), float(beta2),
                       float(1. - beta2), log_beta(beta1), log_beta(beta2), float(eps)};
  // The grid covers the sum of tile counts, even for mixed shard sizes.
  for (int i = 0; i < count; ++i)
    batch.offsets[i + 1] = batch.offsets[i] + (unsigned(batch.shards[i].n) + tile - 1) / tile;
  const auto stream = c10::hip::getCurrentHIPStream().stream();
  advance_steps<<<1, 64, 0, stream>>>(batch, count);
  check_launch();
  update_tiles<<<batch.offsets[count], threads, 0, stream>>>(batch, count, c);
  check_launch();
}
} // namespace infini::ops::aten_ops::dtk
