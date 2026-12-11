#pragma once

#include <infini/ops/runtime.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::hygon {

struct TopkSoftmaxLaunch {
  std::size_t tokens, experts, topk;
  DataType input_type, index_type;
  bool renormalize;
  float softcap, min_sum;
};

struct TopkSoftmaxBuffers {
  const void *input;
  const float *bias;
  const std::uint8_t *padding;
  float *weights;
  void *indices;
  std::int32_t *token_indices;
};

INFINIOPS_INTERNAL void submit_topk_softmax(void *stream, const TopkSoftmaxLaunch &launch,
                                            const TopkSoftmaxBuffers &buffers,
                                            const char *dispatch_name);

} // namespace infini::ops::hygon
