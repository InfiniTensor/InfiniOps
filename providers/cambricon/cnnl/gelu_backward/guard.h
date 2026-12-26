#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
void guard_gelu_input(cnrtQueue_t queue, const void *input, void *output,
                      int count, bool bf16, bool promote);
} // namespace infini::ops::cambricon
