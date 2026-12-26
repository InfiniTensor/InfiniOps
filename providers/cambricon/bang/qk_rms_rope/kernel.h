#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon::qk {
inline constexpr int width = 256;
inline constexpr int workers = 64;

struct Side {
  const unsigned short *x, *weight;
  float *inverse;
  unsigned short *out;
  int pitch;
  const unsigned short *dy;
  unsigned short *dw;
  float *partials;
  // Zero for [T,H,D]. For [H,T,D] gather one row per head.
  int dy_head_stride = 0;
};

struct Pair {
  Side q, k;
  const unsigned short *cosine, *sine;
  int tokens;
  float eps;
  bool offset;
};

void launch(cnrtQueue_t queue, const Pair &pair, int heads, int rotary);
} // namespace infini::ops::cambricon::qk
