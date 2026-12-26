#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
struct SmallAxis {
  static constexpr int max_inner = 131072;
  static constexpr int max_attention_tokens = 384;
  static constexpr int max_rows = 2560;
  static constexpr int triple_tile = 66;
  static constexpr int max_long_rows = 32 * 2 * triple_tile;

  int outer, width, inner;
  bool bf16;
  bool transposed = false;
};
void launch_small_axis_sum(cnrtQueue_t stream, const void *input, void *out, SmallAxis axis);
} // namespace infini::ops::cambricon
