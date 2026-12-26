#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
void launch_long_sqrt(cnrtQueue_t queue, const float *input, float *output, int count);
}
