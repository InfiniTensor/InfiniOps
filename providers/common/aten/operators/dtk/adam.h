#pragma once
#include "../gpu/head.h"

namespace infini::ops::aten_ops::dtk {
// A compact launch argument, copied by value on the current HIP stream.
struct AdamTiles {
  static constexpr int capacity = 32;
  gpu::AdamShard shards[capacity];
  unsigned offsets[capacity + 1];
};

void adam(AdamTiles batch, int count, double lr, double wd, double beta1,
          double beta2, double eps);
} // namespace infini::ops::aten_ops::dtk
