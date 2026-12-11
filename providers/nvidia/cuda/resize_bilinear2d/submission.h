#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace infini::ops::nvidia_resize_bilinear2d {

struct Layout {
  std::size_t channels, input_height, input_width, output_height, output_width;
  std::size_t input_strides[4];
  float scale_height, scale_width;
  bool align_corners;
};

INFINIOPS_INTERNAL bool supports(const Tensor &input, const Tensor &out, std::int64_t height,
                                std::int64_t width, std::optional<double> scales_h,
                                std::optional<double> scales_w, bool invocation = false);
INFINIOPS_INTERNAL Layout prepare_layout(const Tensor &input, const Tensor &out, bool align_corners);
INFINIOPS_INTERNAL void Launch(const void *input, void *out, DataType dtype, Layout layout,
                               std::size_t output_count, cudaStream_t stream);

} // namespace infini::ops::nvidia_resize_bilinear2d
