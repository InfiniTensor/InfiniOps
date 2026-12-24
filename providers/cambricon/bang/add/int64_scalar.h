#pragma once
#include "launch.h"

void launch_cambricon_add_int64_mapped(const void *a, const void *b, void *out,
                                       int count, const infini::ops::AddMapping &mapping,
                                       cnrtQueue_t queue);

void launch_cambricon_add_int64(const void *a, const void *b, void *out, int count, bool left_scalar, bool right_scalar, cnrtQueue_t queue);
