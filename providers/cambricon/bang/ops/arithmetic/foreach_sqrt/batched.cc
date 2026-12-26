#include "../../foreach.h"

void launch_bang_foreach_sqrt(BangList, cnrtQueue_t);

// One small entry per IPU, with no third operand or per-list workspace.
struct SqrtBatch {
  static constexpr int capacity = 32;
  static constexpr int limit = 8192;
  struct Entry {
    const float *input;
    float *output;
    int count;
  } entries[capacity];
  int size;
};
void launch_small_sqrt(SqrtBatch, cnrtQueue_t);
void launch_long_sqrt_list(BangList, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
#if __BANG_ARCH__ == 592
#include "../../../common/long_sqrt.mlu.h"
#endif
namespace {
template<bool refine = false>
__mlu_func__ void dense_sqrt(const float *input, float *out, int count) {
#if __BANG_ARCH__ == 592
  constexpr int refined_tile = 42 * 6 * 64;
  constexpr int sqrt_tile = refine ? refined_tile : 16384;
  __nram__ float x[2][sqrt_tile], y[2][sqrt_tile];
  // Spread short entries across cores while keeping whole 64-float vectors.
  const int per_task = (count + taskDim * 64 - 1) / (taskDim * 64) * 64;
  const int tile = per_task < sqrt_tile ? per_task : sqrt_tile;
  const int stride = taskDim * tile;
  int i = taskId * tile;
  if (i >= count) return;

  bool try_refine = refine;
  int slot = 0;
  int live = count - i < tile ? count - i : tile;
  if (live % 64) __bang_write_value(x[slot] + live / 64 * 64, 64, 0.f);
  __memcpy(x[slot], input + i, live * sizeof(float), GDRAM2NRAM);
  for (;;) {
    // Store the previous tile and prefetch the next in the other slot.
    // A tile with a successor is always full. Pad only in NRAM.
    const int next = slot ^ 1;
    const int remaining = count - i - stride;
    const int ahead = remaining < tile ? remaining : tile;
    if (i >= stride)
      __memcpy_async(out + i - stride, y[next], tile * sizeof(float), NRAM2GDRAM);
    if (ahead > 0) {
      if (ahead % 64) __bang_write_value(x[next] + ahead / 64 * 64, 64, 0.f);
      __memcpy_async(x[next], input + i + stride, ahead * sizeof(float), GDRAM2NRAM);
    }
    // The default scalar sqrtf can round to the adjacent float on mtp_592.
    if (try_refine && live == sqrt_tile) {
      // Stop testing ranges for this task and entry after a fallback.
      // Later tiles can always use the accurate vector implementation.
      try_refine = sqrt_detail::sqrt_tile<refined_tile>(y[slot], x[slot]);
    } else {
      __cn_vector_accurate_sqrt_f32((live + 63) / 64 * 64, y[slot], x[slot]);
    }
    if (i >= stride || ahead > 0) __sync_io();
    if (ahead <= 0) break;
    live = ahead;
    slot = next;
    i += stride;
  }
  __memcpy(out + i, y[slot], live * sizeof(float), NRAM2GDRAM);
#else
  __nram__ float data[256];
  for (int i = taskId * 256; i < count; i += taskDim * 256) {
    const int n = count - i < 256 ? count - i : 256;
    __memcpy(data, input + i, n * sizeof(float), GDRAM2NRAM);
    for (int j = 0; j < n; ++j) data[j] = sqrtf(data[j]);
    __memcpy(out + i, data, n * sizeof(float), NRAM2GDRAM);
  }
#endif
}

template<bool refine>
__mlu_global__ void sqrt_list(BangList list) {
  if (__is_mpu()) return;
  for (int j = 0; j < list.size; ++j) {
    const auto &entry = list.entries[j];
    dense_sqrt<refine>(entry.other, entry.self, entry.count);
  }
}

__mlu_global__ void small_sqrt(SqrtBatch list) {
  if (__is_mpu()) return;
#if __BANG_ARCH__ == 592
  __nram__ float input[SqrtBatch::limit], output[SqrtBatch::limit];
  for (int i = taskId; i < list.size; i += taskDim) {
    const auto &entry = list.entries[i];
    const int n = entry.count;
    if (n % 64) __bang_write_value(input + n / 64 * 64, 64, 0.f);
    __memcpy(input, entry.input, n * sizeof(float), GDRAM2NRAM);
    __cn_vector_accurate_sqrt_f32((n + 63) / 64 * 64, output, input);
    __memcpy(entry.output, output, n * sizeof(float), NRAM2GDRAM);
  }
#else
  for (int i = 0; i < list.size; ++i) {
    const auto &entry = list.entries[i];
    dense_sqrt(entry.input, entry.output, entry.count);
  }
#endif
}
} // namespace
void launch_long_sqrt_list(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  sqrt_list<true><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
void launch_small_sqrt(SqrtBatch list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  small_sqrt<<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
void launch_bang_foreach_sqrt(BangList list, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  sqrt_list<false><<<grid, cnrtFuncTypeUnion1, queue>>>(list);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/foreach_sqrt.h>
#include <algorithm>
#include <cstring>
namespace {
struct Native final : ListKernel<contracts::ForeachSqrt> {
  // Only shape and device are stable across Plan.run calls. Repack all
  // pointers on every submission and use the caller's current queue.
  bool long_list = false;
  Native(const Context &ctx, const Args &a, const Attrs &) {
    std::size_t live = 0;
    for (const auto &t : a.self) {
      if (!t.numel()) continue;
      if (t.numel() < (1 << 24)) return;
      ++live;
    }
    cnrtDeviceProp_t prop{};
    long_list = live >= 2 && cnrtGetDeviceProperties(&prop, ctx.device.index()) == cnrtSuccess &&
                std::strcmp(prop.name, "MLU590-M9D") == 0;
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (long_list) {
      submit(ctx, a, 0.f, &a.other, nullptr, launch_long_sqrt_list);
      return;
    }
    if (a.self.size() <= BangList::capacity ||
        std::any_of(a.self.begin(), a.self.end(),
                    [](const Tensor &t) { return t.numel() > SqrtBatch::limit; })) {
      submit(ctx, a, 0.f, &a.other, nullptr, launch_bang_foreach_sqrt);
      return;
    }
    SqrtBatch list{};
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    for (std::size_t i = 0; i < a.self.size(); ++i) {
      const auto n = a.self[i].numel();
      if (!n) continue;
      list.entries[list.size++] = {static_cast<const float *>(a.other[i].data()),
                                   static_cast<float *>(output_of(a.self[i])), int(n)};
      if (list.size == SqrtBatch::capacity) {
        launch_small_sqrt(list, queue);
        list.size = 0;
      }
    }
    if (list.size) launch_small_sqrt(list, queue);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
