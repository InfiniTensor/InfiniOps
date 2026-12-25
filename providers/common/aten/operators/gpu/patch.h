#pragma once

namespace infini::ops::aten_ops::gpu {
// Layout is expressed in terms of the spatial input grid. Width and row
// count refer to the rows seen by the normalization.
struct PatchRows {
  int rows, width, grid_width;
  bool packed, pre, pooled_transposed;
  float eps;
  const unsigned short *x, *weight;
  unsigned short *out;
  float *inverse;
  float *mean = nullptr;
  const unsigned short *bias = nullptr;
  unsigned short *pooled = nullptr;
  const unsigned short *dy = nullptr;
  unsigned short *dw = nullptr, *dbias = nullptr;
};

void project_layout(const void *x, void *packed, const void *dp, void *dx,
                    int width, int count, const void *dy, void *dbias, int channels);
void merge_norm(const PatchRows &a);
void pool_norm(const PatchRows &a);
} // namespace infini::ops::aten_ops::gpu
