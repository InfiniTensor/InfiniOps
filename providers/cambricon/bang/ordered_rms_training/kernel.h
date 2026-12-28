#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon::ordered {
using Word = unsigned short;
constexpr int model_width = 2560;
constexpr int head_width = 256;
template<int Width> constexpr int max_rows = Width == head_width ? 4096 : 1024;

struct Rows {
  const Word *x, *w;
  int count, width;
  Word *out;
  const float *r;
  const Word *second = nullptr; // skip or dy
  Word *residual = nullptr;    // sum or dskip
  const Word *dsum = nullptr;
  Word *dw = nullptr;
  float *matrix = nullptr, *products = nullptr;
  float *rows = nullptr, *cols = nullptr;
};

void square(cnrtQueue_t, Rows);
void scale(cnrtQueue_t, Rows, float eps, float *scaled, float *ones);
void output(cnrtQueue_t, Rows);
void products(cnrtQueue_t, Rows);
void gradients(cnrtQueue_t, Rows);
} // namespace infini::ops::cambricon::ordered
