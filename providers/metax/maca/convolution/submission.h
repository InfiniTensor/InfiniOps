#pragma once

#include "../../../common/cuda_style/convolution/metadata.h"

namespace infini::ops::metax {

struct ConvolutionLaunch {
  std::size_t outputs, dimensions, kernel_elements;
  std::int64_t groups;
  DataType dtype;
  bool has_bias;
};

INFINIOPS_INTERNAL void submit_convolution(
    void *stream, const cuda_style::ConvolutionMetadata &views, const ConvolutionLaunch &launch,
    const void *input, const void *weight, const void *bias, void *out);

} // namespace infini::ops::metax
