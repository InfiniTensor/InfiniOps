#pragma once

#include <cnrt.h>

void launch_vision_pool(const void *input, void *output, void *indices,
                        int planes, int height, int width, int out_height, int out_width,
                        int kernel_height, int kernel_width, int stride_height, int stride_width,
                        int pad_height, int pad_width, int average, cnrtQueue_t queue);


void launch_pool_index_fix(const void*, void*, const void*, void*, int, cnrtQueue_t);
