#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <optional>

namespace infini::ops::nvidia_moe_topk {

struct Geometry {
  int device_index;
  std::int32_t tokens, experts, topk;
  DataType input_dtype, index_dtype;
  bool renormalize;
};

struct Bindings {
  const void *input;
  const float *bias;
  const std::uint8_t *padding;
  float *weights;
  void *indices;
  std::int32_t *token_indices;
};

inline Bindings bind(const Tensor &input, const std::optional<Tensor> &bias,
                     const std::optional<Tensor> &padding, const Tensor &weights,
                     const Tensor &indices, const Tensor &token_indices) {
  return {input.data(), bias ? static_cast<const float *>(bias->data()) : nullptr,
          padding ? static_cast<const std::uint8_t *>(padding->data()) : nullptr,
          static_cast<float *>(const_cast<void *>(weights.data())), const_cast<void *>(indices.data()),
          static_cast<std::int32_t *>(const_cast<void *>(token_indices.data()))};
}

INFINIOPS_INTERNAL void submit_softmax(cudaStream_t stream, const Geometry &geometry,
                                      const Bindings &buffers, float softcap, float min_sum);
INFINIOPS_INTERNAL void submit_sigmoid(cudaStream_t stream, const Geometry &geometry,
                                      const Bindings &buffers, float routed_scale);

} // namespace infini::ops::nvidia_moe_topk
