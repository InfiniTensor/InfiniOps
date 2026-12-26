#pragma once

#include <cnrt.h>

namespace infini::ops::cambricon {
void launch_addcdiv(cnrtQueue_t queue, const void *input, const void *left, const void *right,
                    void *out, int count, float value);
} // namespace infini::ops::cambricon
