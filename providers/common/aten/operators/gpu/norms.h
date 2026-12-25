#pragma once

namespace infini::ops::aten_ops::gpu {
// Contiguous weights, statistics and results. Input rows may be pitched,
// e.g. Q from a packed query/gate projection. dy selects the adjoint.
struct RmsRows {
  int rows, width, pitch;
  bool offset;
  float eps;
  const unsigned short *x, *weight;
  float *inverse;
  unsigned short *out;
  const unsigned short *dy = nullptr;
  unsigned short *dw = nullptr;
  const unsigned short *residual = nullptr;
  unsigned short *sum = nullptr;
  const unsigned short *gate = nullptr;
  unsigned short *dgate = nullptr;
  const unsigned short *cosine = nullptr, *sine = nullptr;
  int heads = 0, rotary = 0;

  // Only weight gradients of tall matrices need a second reduction.
  int parts() const { return dw && rows > 1024 ? (rows - 1) / 256 + 1 : 1; }
};

void rms(const RmsRows &rows, float *partials);
} // namespace infini::ops::aten_ops::gpu
