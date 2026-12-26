#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon::masked {
constexpr int capacity = 1024;

struct Layout {
  int heads, queries, width, groups, mask_batches, matrices;
  float scale;
};

void forward(cnrtQueue_t, Layout, const void *score, const void *mask, void *prob, float *saved);
void backward(cnrtQueue_t, Layout, const void *dy, const float *saved, void *dx);
} // namespace infini::ops::cambricon::masked
