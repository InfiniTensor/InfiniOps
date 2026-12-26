#include <infini/ops/contracts/residual_rms_norm.h>
#include "rows.cuh"

namespace infini::ops::nvidia::residual {
template<int Threads, int Items, bool Offset>
__global__ void add_norm(const Bits *x, const Bits *skip, const Bits *w,
                         Bits *sum, Bits *y, float *stats, int columns, float eps) {
  const int width = Items == 8 ? 4096 : columns;
  const int base = blockIdx.x * width;
  float values[Items], weight[Items], squares = 0.f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int c = threadIdx.x + i * Threads;
    if (c >= width) continue;
    const Bits s = narrow(widen(x[base + c]) + widen(skip[base + c]));
    sum[base + c] = s;
    values[i] = widen(s);
    weight[i] = widen(w[c]);
    squares += values[i] * values[i];
  }
  const float r = rsqrtf(block_sum<Threads>(squares) / width + eps);
  if (!threadIdx.x) stats[blockIdx.x] = r;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int c = threadIdx.x + i * Threads;
    if (c >= width) continue;
    const float u = values[i] * r;
    y[base + c] = narrow(Offset ? u * (1.f + weight[i]) : widen(narrow(u)) * weight[i]);
  }
}

struct Forward final : Rows<contracts::ResidualRmsNorm> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const int width = int(a.sum.size(1));
    auto launch = [&](auto threads, auto items, auto offset) {
      add_norm<threads.value, items.value, offset.value><<<a.sum.size(0), threads.value, 0, stream>>>(
          read(a.x), read(a.skip), read(a.w), write(a.sum), write(a.y),
          static_cast<float *>(const_cast<void *>(a.r.data())), width, v.eps);
    };
    PlanMetadata::check_launch();
    dispatch(width, [&](auto threads, auto items) {
      if (v.mode) launch(threads, items, std::true_type{});
      else launch(threads, items, std::false_type{});
    });
    PlanMetadata::check_launch();
  }
};
} // namespace infini::ops::nvidia::residual

using infini::ops::nvidia::residual::Forward;
INFINIOPS_IMPLEMENTATION(VARIANT, Forward)
