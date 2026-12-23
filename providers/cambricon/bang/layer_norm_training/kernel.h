#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
inline constexpr int norm_width_limit = 8192;
void layer_norm(const void *, const void *, const void *, void *, void *, void *,
                int rows, int width, float eps, cnrtQueue_t queue);
}
