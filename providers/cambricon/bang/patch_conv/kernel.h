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
