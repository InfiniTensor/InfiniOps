#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>
#include "../plan_metadata.h"
#include "../../../common/cuda_style/convolution/metadata.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace infini::ops::nvidia_convolution {

inline int block_size(int max_threads) {
  if (max_threads >= 1024) return 1024;
  if (max_threads >= 512) return 512;
  if (max_threads >= 256) return 256;
  return 128;
}

// Compact value parameters for spatial 2D, including arbitrary valid strides.
struct Layout2D {
  std::size_t input_h, input_w, out_channels, out_h, out_w;
  std::size_t channels_per_group, outputs_per_group, kernel_h, kernel_w;
  std::int64_t pad_h, pad_w, step_h, step_w, dil_h, dil_w;
  Tensor::Stride x[4], w[4], y[4], bias;
};

class INFINIOPS_INTERNAL Submission {
public:
  Submission(const Tensor &input, const Tensor &weight, const std::optional<Tensor> &bias,
             const Tensor &out, const std::vector<std::int64_t> &stride,
             const std::vector<std::int64_t> &padding, const std::vector<std::int64_t> &dilation,
             std::int64_t groups);
  bool compatible(cudaStream_t stream) const { return metadata_.compatible(stream); }
  Submission(const Submission &) = delete;
  Submission &operator=(const Submission &) = delete;

  void run(cudaStream_t stream, const void *input, const void *weight,
           const void *bias, void *out) const;

private:
  template <class T, unsigned int Block>
  void launch(cudaStream_t stream, const void *input, const void *weight,
              const void *bias, void *out) const;
  template <class T>
  void dispatch_block(cudaStream_t stream, const void *input, const void *weight,
                      const void *bias, void *out) const;

  DataType dtype_;
  std::size_t output_size_, spatial_dims_, kernel_elements_ = 1;
  std::int64_t groups_;
  bool has_bias_;
  int block_size_;
  nvidia::PlanMetadata metadata_;
  cuda_style::ConvolutionMetadata views_{};
  Layout2D layout_{};
};

} // namespace infini::ops::nvidia_convolution
