#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
void launch_inplace_div(cnrtQueue_t queue, const float *lhs, const float *rhs,
                        float *out, int count, bool scalar);
void copy_div_result(cnrtQueue_t queue, const float *src, float *dst, int count);
} // namespace infini::ops::cambricon
