#pragma once
#include <cstdint>

namespace infini::ops::aten_ops::gpu {
void split_embeddings(const int64_t *ids, const int *pos, int images, const void *dy,
                      void *table, void *dimage, int rows, int width, int64_t padding, float scale);
void replace_gradient(const int64_t *keys, const int64_t *order, const void *dy, void *table,
                      int rows, int width, int64_t padding, float scale);
void embed(const int64_t *ids, const void *table, const void *image, const int *positions,
           void *y, int rows, int width, int replacements, float scale);
void bias_gradient(const void *dy, const void *pre, void *dx, void *dbias,
                   int rows, int width, int kind, float *partial);
void bias_activation(const void *x, const void *bias, void *y, void *pre, int rows, int width, int act);
} // namespace infini::ops::aten_ops::gpu
