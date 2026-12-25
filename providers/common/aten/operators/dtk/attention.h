#pragma once

#include <cstdint>

namespace infini::ops::aten_ops::dtk {
// One CTA per 4096-element FP32 row. Only the LSE layout is strided.
void normalize(float *scores, float *lse, int64_t head_stride, int64_t row_stride,
               int heads, int rows, float scale, bool reverse);
void gradient(float *dp, const float *p, int rows, float scale);
} // namespace infini::ops::aten_ops::dtk
