#pragma once

#include <cnrt.h>

void launch_vision_pool(const void *input, void *output, void *indices,
                        int planes, int height, int width, int out_height, int out_width,
                        int kernel_height, int kernel_width, int stride_height, int stride_width,
                        int pad_height, int pad_width, int average, cnrtQueue_t queue);


void launch_pool_index_fix(const void*, void*, const void*, void*, int, cnrtQueue_t);

struct PoolWindow {
  long long h, w, oh, ow, channels, count;
  long long kh, kw, sh, sw, ph, pw, dh, dw, divisor;
  long long x[4], y[4], idx[4];
  int maximum, include;
};
void launch_windows(const void *, void *, void *, PoolWindow, cnrtQueue_t);
