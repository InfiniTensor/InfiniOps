#pragma once
#include <cnrt.h>
namespace infini::ops::cambricon {
struct PatchLayout { int images, channels, pixels, patch_width, patch_height, patch_rows, inputs; };
void launch_patch_conv(const void *, const void *, const void *, void *, PatchLayout, cnrtQueue_t);
}
namespace infini::ops::cambricon {
inline constexpr int max_line = 8192;
inline constexpr int max_taps = 128;
struct DepthwiseShape { int rows, channels, width, outputs, taps, padding; };
void depthwise(const void *, const void *, void *, DepthwiseShape, cnrtQueue_t);
}

namespace infini::ops::cambricon {
struct SpatialLayout {
  long long x[5], w[5], y[5], bias;
  int extent[3], filter[3], output[3], stride[3], padding[3], dilation[3];
  int rank, count, channels, inputs, groups, plane, taps;
};
void spatial(const void *, const void *, const void *, void *, SpatialLayout, int, cnrtQueue_t);
}
