#pragma once
#include <cnrt.h>

void launch_cambricon_add_int64_scalar(const void *a, const void *b, void *out, cnrtQueue_t queue);
