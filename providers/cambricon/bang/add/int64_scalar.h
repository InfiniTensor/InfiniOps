#pragma once
#include <cnrt.h>

void launch_cambricon_add_int64(const void *a, const void *b, void *out, int count, bool left_scalar, bool right_scalar, cnrtQueue_t queue);
