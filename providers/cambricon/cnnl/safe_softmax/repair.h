#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
inline constexpr int safe_max_width = 8192;
void repair_masked_rows(const void *input, void *out, int rows, int width, cnrtQueue_t queue);
} // namespace infini::ops::cambricon
