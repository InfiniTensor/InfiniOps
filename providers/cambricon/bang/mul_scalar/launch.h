#pragma once

#include <cnrt.h>
#include <cstddef>

void launch_cambricon_mul_scalar(cnrtQueue_t queue, cnrtDim3_t grid, const void *input,
                                void *output, std::size_t count, float factor);
