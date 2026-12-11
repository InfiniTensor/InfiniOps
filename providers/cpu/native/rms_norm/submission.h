#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::cpu {
struct RmsNormLayout {
  std::size_t batches, heads, width;
  std::ptrdiff_t input_batch, input_head, out_batch, out_head;
};

template <class Strides>
RmsNormLayout rms_norm_layout(std::size_t batches, std::size_t heads, std::size_t width,
                             const Strides &input, const Strides &out) {
  return {batches, heads, width,
          input.size() > 1 ? input[0] : 0, input.size() > 1 ? input[1] : input[0],
          out.size() > 1 ? out[0] : 0, out.size() > 1 ? out[1] : out[0]};
}

INFINIOPS_INTERNAL void submit_rms_norm(const void *input, const void *weight, void *out,
                                         DataType dtype, float eps, RmsNormLayout layout);
} // namespace infini::ops::cpu
