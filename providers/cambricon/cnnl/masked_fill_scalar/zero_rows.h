#pragma once

#include <cnrt.h>

namespace infini::ops::cambricon {
void masked_zero_rows(void *out, const void *mask, int rows, cnrtQueue_t queue);
} // namespace infini::ops::cambricon
