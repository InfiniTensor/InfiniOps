#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon::frozen {
using Word = unsigned short;
constexpr int max_rows = 65536;
constexpr int narrow = 128, wide = 4096;
struct Rows {
  const Word *x, *w, *dy;
  const float *r, *dr;
  float *matrix;
  Word *out;
  int count, width;
};
enum Stage { Square, Output, Products, Gradients };
void submit(cnrtQueue_t, Rows, Stage);
void scale(cnrtQueue_t, Rows, float eps, float *scaled, float *ones);
} // namespace infini::ops::cambricon::frozen
