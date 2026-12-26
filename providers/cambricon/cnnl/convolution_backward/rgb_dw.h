#pragma once

#include <cnrt.h>

namespace infini::ops::cambricon::rgb_dw {
inline constexpr int pitch = 640;
void launch(const float *x, const float *dy, float *dw, float *db, float *packed,
            int rows, int cols, cnrtQueue_t queue);
} // namespace infini::ops::cambricon::rgb_dw
