#ifndef INFINI_OPS_BASE_PLE_PAGED_DEPTHWISE_CONV1D_H_
#define INFINI_OPS_BASE_PLE_PAGED_DEPTHWISE_CONV1D_H_

#include <cstddef>
#include <limits>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Depthwise dilated causal convolution of Qwen4 PLE with per-request state.
//   input  [batch, sequence, channels], weight [channels, 1, kernel]
//   state  [state_rows, channels, (kernel - 1) * dilation]
//   out[b, t, c] = sum_j weight[c, 0, j] * window(t + j * dilation)
// with window = state[init_indices[b], c, :] ++ input[b, :, c], i.e. a causal
// cross-correlation where tap j reads x(t - (kernel - 1 - j) * dilation).
// Afterwards state[final_indices[b], c, :] holds the last state_len inputs of
// the request. Row 0 of the pool is the canonical fresh row (all zeros).
// Slot indices must be in range. Each destination belongs to one request
// and must not alias another request's source. Keep buffers alive and
// addresses fixed on graph replay. Update indices in stream order.
class PlePagedDepthwiseConv1d : public Operator<PlePagedDepthwiseConv1d> {
 public:
  PlePagedDepthwiseConv1d(const Tensor input, const Tensor weight, Tensor state,
                          const Tensor init_indices, const Tensor final_indices,
                          int64_t dilation, Tensor out) {
    if (!(input.ndim() == 3 && weight.ndim() == 3 && weight.size(1) == 1 &&
          weight.size(0) == input.size(2) && dilation > 0 &&
          weight.size(2) >= 2 &&
          weight.size(2) - 1 <= static_cast<size_t>(INT64_MAX / dilation)))
      throw std::invalid_argument("ple_paged_depthwise_conv1d: invalid input");
    const int64_t state_len =
        static_cast<int64_t>(weight.size(2) - 1) * dilation;
    if (!(state.ndim() == 3 && state.size(0) > 0 &&
          state.size(1) == input.size(2) &&
          static_cast<int64_t>(state.size(2)) == state_len))
      throw std::invalid_argument("ple_paged_depthwise_conv1d: invalid state");
    if (!(out.shape() == input.shape() && out.dtype() == input.dtype() &&
          state.dtype() == input.dtype() && weight.dtype() == input.dtype()))
      throw std::invalid_argument("ple_paged_depthwise_conv1d: invalid out");
    if (!((init_indices.dtype() == DataType::kInt32 ||
           init_indices.dtype() == DataType::kInt64) &&
          init_indices.dtype() == final_indices.dtype() &&
          init_indices.ndim() == 1 && final_indices.ndim() == 1 &&
          init_indices.numel() == input.size(0) &&
          final_indices.numel() == input.size(0)))
      throw std::invalid_argument(
          "ple_paged_depthwise_conv1d: invalid index tensors");
    for (const auto& tensor :
         {input, weight, state, init_indices, final_indices, out}) {
      if (!(tensor.device() == input.device() && tensor.IsContiguous()))
        throw std::invalid_argument(
            "ple_paged_depthwise_conv1d: invalid tensor");
    }
  }

  virtual void operator()(const Tensor input, const Tensor weight, Tensor state,
                          const Tensor init_indices, const Tensor final_indices,
                          int64_t dilation, Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
