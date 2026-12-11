#pragma once
#include <cnrt.h>
void launch_maxpool_backward(const void *grad, const void *indices, void *output,
                             int planes, int input_count, int output_count, cnrtQueue_t queue);
