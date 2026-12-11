#pragma once

#include <cnrt.h>

void launch_cambricon_rotary_cache(void *output, int dtype, int length,
                                   float base, cnrtQueue_t queue);
