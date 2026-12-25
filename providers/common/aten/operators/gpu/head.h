#pragma once
#include <cstdint>

namespace infini::ops::aten_ops::gpu {
void candidates(const void *x, const void *w, const int64_t *ids, float *scores,
                int width, int k, int64_t pitch);
void candidates_backward(const void *x, const void *w, const int64_t *ids, const float *dscores,
                         void *dx, void *dw, int width, int k, int64_t pitch);

constexpr int ce_block = 4096;
void entropy(const void *logits, bool bf16, const int64_t *target, float *maximum,
             float *inverse, float *loss, int rows, int width, int64_t pitch, float *partial);
void entropy_backward(const void *logits, bool bf16, const int64_t *target,
                      const float *maximum, const float *inverse, const float *dy, void *out,
                      int rows, int width, int64_t pitch, int64_t start, int64_t vocab);
struct AdamShard {
  const void *grad;
  float *master, *m, *v;
  int64_t *step;
  void *param;
  int n;
};
struct AdamBatch {
  static constexpr unsigned capacity = 8;
  AdamShard shards[capacity];
};
void adam(AdamBatch batch, int count, double lr, double wd, double beta1, double beta2, double eps);
} // namespace infini::ops::aten_ops::gpu
