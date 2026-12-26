#include "../../foreach.h"

void launch_bang_foreach_addcmul_scalar(BangList, cnrtQueue_t);

// A repeated gradient needs only one read pointer per entry.
struct SquareList {
  static constexpr int capacity = 32;
  struct Entry {
    float *self;
    const float *gradient;
    int count;
  } entries[capacity];
  int size;
  float alpha;
};
void launch_addcmul_squares(SquareList, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
struct Op {
  static __mlu_func__ float apply(float x, float y, float z, float alpha) {
    return alpha == 1.f ? fmaf(y, z, x) : fmaf(alpha, y * z, x);
  }
};

__mlu_global__ void addcmul_squares(SquareList list) {
  if (__is_mpu()) return;
#if __BANG_ARCH__ == 592
  constexpr int tile = 8192;
  __nram__ float x[2][tile], g[2][tile], out[2][tile], alpha[tile];
  __bang_write_value(alpha, tile, list.alpha);
  for (int j = 0; j < list.size; ++j) {
    const auto &entry = list.entries[j];
    // Distribute short entries across tasks rather than serializing the
    // entire list on the first task. Long tensors use the full grid.
    const bool short_entry = entry.count <= 2048;
    if (short_entry && taskId != j % taskDim) continue;
    const int per_task = (entry.count + taskDim * 64 - 1) / (taskDim * 64) * 64;
    const int block = short_entry ? entry.count : (per_task < tile ? per_task : tile);
    const int stride = taskDim * block;
    int first = short_entry ? 0 : taskId * block;
    if (first >= entry.count) continue;
    int slot = 0;
    int n = entry.count - first < block ? entry.count - first : block;
    if (n % 64) {
      __bang_write_value(x[slot] + n / 64 * 64, 64, 0.f);
      __bang_write_value(g[slot] + n / 64 * 64, 64, 0.f);
    }
    __memcpy(x[slot], entry.self + first, n * sizeof(float), GDRAM2NRAM);
    __memcpy(g[slot], entry.gradient + first, n * sizeof(float), GDRAM2NRAM);
    for (;;) {
      const int other = slot ^ 1;
      const int left = entry.count - first - stride;
      const int next = left < block ? left : block;
      // Previous output and next inputs never share storage in the other slot.
      if (first >= stride)
        __memcpy_async(entry.self + (first - stride), out[other], block * sizeof(float), NRAM2GDRAM);
      if (next > 0) {
        if (next % 64) {
          __bang_write_value(x[other] + next / 64 * 64, 64, 0.f);
          __bang_write_value(g[other] + next / 64 * 64, 64, 0.f);
        }
        __memcpy_async(x[other], entry.self + (first + stride), next * sizeof(float), GDRAM2NRAM);
        __memcpy_async(g[other], entry.gradient + (first + stride), next * sizeof(float), GDRAM2NRAM);
      }
      // Round the square first, then fuse exactly. BANG FUSION_FMA can
      // differ from scalar fmaf by one ULP on mtp_592.
      const int padded = (n + 63) / 64 * 64;
      __bang_mul(g[slot], g[slot], g[slot], padded);
      __cn_vector_fma_f32(padded, out[slot], alpha, g[slot], x[slot]);
      if (first >= stride || next > 0) __sync_io();
      if (next <= 0) break;
      first += stride;
      slot = other;
      n = next;
    }
    __memcpy(entry.self + first, out[slot], n * sizeof(float), NRAM2GDRAM);
  }
#else
  // Keep the scalar operation even for a non-592 binary loaded on a
  // compatible device. Do not require vector math or the large NRAM tile.
  constexpr int tile = 256;
  __nram__ float x[tile], g[tile];
  for (int j = 0; j < list.size; ++j) {
    const auto &entry = list.entries[j];
    for (int first = taskId * tile; first < entry.count; first += taskDim * tile) {
      const int n = entry.count - first < tile ? entry.count - first : tile;
      __memcpy(x, entry.self + first, n * sizeof(float), GDRAM2NRAM);
      __memcpy(g, entry.gradient + first, n * sizeof(float), GDRAM2NRAM);
      for (int i = 0; i < n; ++i) x[i] = Op::apply(x[i], g[i], g[i], list.alpha);
      __memcpy(entry.self + first, x, n * sizeof(float), NRAM2GDRAM);
    }
  }
#endif
}
} // namespace
void launch_addcmul_squares(SquareList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 16, 1};
  addcmul_squares<<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
void launch_bang_foreach_addcmul_scalar(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  list_kernel<Op, 2, true><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/foreach_addcmul_scalar.h>
#include <cstring>
namespace {
struct Native final : ListKernel<contracts::ForeachAddcmulScalar> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    // Aliases can change on every run. Validate the full list before launching.
    const float alpha = float(v.alpha);
    bool square = alpha != 1.f && (a.self.size() > 1 || a.self.front().numel() > 256);
    bool live = false;
    for (std::size_t i = 0; square && i < a.self.size(); ++i) {
      if (!a.self[i].numel()) continue;
      live = true;
      square = a.other[i].data() == a.third[i].data();
    }
    if (square && !live) return;
    // Other devices and failed capability queries retain the original kernel.
    cnrtDeviceProp_t prop{};
    if (!square || cnrtGetDeviceProperties(&prop, ctx.device.index()) != cnrtSuccess ||
        std::strcmp(prop.name, "MLU590-M9D") != 0) {
      submit(ctx, a, alpha, &a.other, &a.third, launch_bang_foreach_addcmul_scalar);
      return;
    }
    SquareList list{};
    list.alpha = alpha;
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    for (std::size_t i = 0; i < a.self.size(); ++i) {
      const auto n = a.self[i].numel();
      if (!n) continue;
      list.entries[list.size++] = {static_cast<float *>(output_of(a.self[i])),
                                   static_cast<const float *>(a.other[i].data()), int(n)};
      if (list.size == SquareList::capacity) {
        launch_addcmul_squares(list, queue);
        list.size = 0;
      }
    }
    if (list.size) launch_addcmul_squares(list, queue);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
