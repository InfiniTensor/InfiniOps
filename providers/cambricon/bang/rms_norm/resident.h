#pragma once

#include <cnrt.h>

namespace infini::ops::cambricon::rms {
inline constexpr int width = 5120;
inline constexpr int max_rows = 8192;
inline constexpr int tasks = 32;

struct Rows {
  const unsigned short *input;
  const unsigned short *weight;
  unsigned short *out;
  int rows;
  float eps;
};

cnrtRet_t launch(Rows args, cnrtQueue_t queue);
} // namespace infini::ops::cambricon::rms
