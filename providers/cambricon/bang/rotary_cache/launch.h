#pragma once

#include <cnrt.h>

void launch_cambricon_rotary_cache(void *output, int dtype, int length, int width,
                                   float base, cnrtQueue_t queue);
