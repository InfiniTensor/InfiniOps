#pragma once

#include <cnrt.h>
#include <cstddef>

void launch_cambricon_add_fp32_scalar(const void *input, const void *scalar,
                                     void *output, std::size_t count, cnrtQueue_t queue);
