#include "../../foreach.h"

void launch_bang_foreach_lerp_scalar(BangList, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
struct Op {
  static __mlu_func__ float apply(float x, float y, float, float alpha) {
    const float delta = y - x;
    return fabsf(alpha) < 0.5f ? x + alpha * delta
                    : y - (1.f - alpha) * delta;
  }
};

__mlu_global__ void lerp_list(BangList list) {
  if (__is_mpu()) return;
  constexpr int tile = 8192;
  __nram__ float x[2][tile], y[2][tile], delta[2][tile];
  const float a = list.alpha;
  for (int j = 0; j < list.size; ++j) {
    const auto &entry = list.entries[j];
    const int per_task = (entry.count + taskDim * 64 - 1) / (taskDim * 64) * 64;
    const int block = per_task < tile ? per_task : tile;
    const int stride = taskDim * block;
    int first = taskId * block;
    if (first >= entry.count) continue;
    int slot = 0;
    int n = entry.count - first < block ? entry.count - first : block;
    if (n % 64) {
      __bang_write_value(x[slot] + n / 64 * 64, 64, 0.f);
      __bang_write_value(y[slot] + n / 64 * 64, 64, 0.f);
    }
    __memcpy(x[slot], entry.self + first, n * sizeof(float), GDRAM2NRAM);
    __memcpy(y[slot], entry.other + first, n * sizeof(float), GDRAM2NRAM);
    for (;;) {
      const int other = slot ^ 1;
      const int left = entry.count - first - stride;
      const int next = left < block ? left : block;
      // The previous output and next inputs use disjoint storage in the other slot.
      if (first >= stride)
        __memcpy_async(entry.self + (first - stride), delta[other], block * sizeof(float), NRAM2GDRAM);
      if (next > 0) {
        if (next % 64) {
          __bang_write_value(x[other] + next / 64 * 64, 64, 0.f);
          __bang_write_value(y[other] + next / 64 * 64, 64, 0.f);
        }
        __memcpy_async(x[other], entry.self + (first + stride), next * sizeof(float), GDRAM2NRAM);
        __memcpy_async(y[other], entry.other + (first + stride), next * sizeof(float), GDRAM2NRAM);
      }
      const int padded = (n + 63) / 64 * 64;
      // Keep both FP32 rounding boundaries, including for exact aliases.
      __bang_sub(delta[slot], y[slot], x[slot], padded);
      if (fabsf(a) < .5f) {
        __bang_mul_scalar(delta[slot], delta[slot], a, padded);
        __bang_add(delta[slot], x[slot], delta[slot], padded);
      } else {
        __bang_mul_scalar(delta[slot], delta[slot], 1.f - a, padded);
        __bang_sub(delta[slot], y[slot], delta[slot], padded);
      }
      if (first >= stride || next > 0) __sync_io();
      if (next <= 0) break;
      first += stride;
      slot = other;
      n = next;
    }
    __memcpy(entry.self + first, delta[slot], n * sizeof(float), NRAM2GDRAM);
  }
}
} // namespace
void launch_bang_foreach_lerp_scalar(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  // A single short tail does not amortize the vector pipeline setup.
  if (list.size == 1 && list.entries[0].count <= 256) {
    list_kernel<Op, 1, true><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  } else {
    int largest = 0;
    for (int i = 0; i < list.size; ++i)
      if (list.entries[i].count > largest) largest = list.entries[i].count;
    const cnrtDim3_t wide = {4, 16, 1};
    const auto dim = largest >= 32 * 8192 ? wide : grid;
    lerp_list<<<dim, cnrtFuncTypeUnion1, queue>>>(list);
  }
  check_bang_launch();
}
#else
#include <infini/ops/contracts/foreach_lerp_scalar.h>
namespace {
struct Native final : ListKernel<contracts::ForeachLerpScalar> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    submit(ctx, a, float(v.alpha), &a.other, nullptr, launch_bang_foreach_lerp_scalar);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
