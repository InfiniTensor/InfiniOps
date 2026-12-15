#ifndef INFINI_OPS_BASE_PLE_PAGED_DEPTHWISE_CONV1D_H_
#define INFINI_OPS_BASE_PLE_PAGED_DEPTHWISE_CONV1D_H_

#include <cassert>
#include <cstddef>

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
class PlePagedDepthwiseConv1d : public Operator<PlePagedDepthwiseConv1d> {
 public:
  PlePagedDepthwiseConv1d(const Tensor input, const Tensor weight, Tensor state,
                          const Tensor init_indices, const Tensor final_indices,
                          int64_t dilation, Tensor out) {
    assert(input.ndim() == 3 && weight.ndim() == 3 && weight.size(1) == 1 &&
           weight.size(0) == input.size(2) && dilation > 0 &&
           weight.size(2) >= 2);
    const int64_t state_len =
        static_cast<int64_t>(weight.size(2) - 1) * dilation;
    assert(state.ndim() == 3 && state.size(0) > 0 &&
           state.size(1) == input.size(2) &&
           static_cast<int64_t>(state.size(2)) == state_len);
    assert(out.shape() == input.shape() && out.dtype() == input.dtype() &&
           state.dtype() == input.dtype() && weight.dtype() == input.dtype());
    assert((init_indices.dtype() == DataType::kInt32 ||
            init_indices.dtype() == DataType::kInt64) &&
           init_indices.dtype() == final_indices.dtype() &&
           init_indices.ndim() == 1 && final_indices.ndim() == 1 &&
           init_indices.numel() == input.size(0) &&
           final_indices.numel() == input.size(0));
    for (const auto& tensor :
         {input, weight, state, init_indices, final_indices, out}) {
      assert(tensor.device() == input.device() && tensor.IsContiguous());
    }
  }

  virtual void operator()(const Tensor input, const Tensor weight, Tensor state,
                          const Tensor init_indices, const Tensor final_indices,
                          int64_t dilation, Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
