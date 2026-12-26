#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon::offset_rms {
using Word = unsigned short;
inline constexpr int width = 2560;
inline constexpr int workers = 32;

struct Rows {
  const Word *x, *w;
  int count;
  float eps;
  const Word *skip = nullptr, *dy = nullptr, *dsum = nullptr;
  const float *saved = nullptr;
  Word *out = nullptr, *sum = nullptr, *dskip = nullptr, *dw = nullptr;
  float *inverse = nullptr, *partials = nullptr;
};

void launch(cnrtQueue_t queue, Rows rows);
} // namespace infini::ops::cambricon::offset_rms
