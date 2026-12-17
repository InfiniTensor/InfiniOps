#ifndef INFINI_OPS_BASE_PLE_GATE_H_
#define INFINI_OPS_BASE_PLE_GATE_H_

#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Qwen4 PLE gate with the vLLM qwen4_exp contract. The three norm weights
// are checkpoint deltas, so the normalization applies (1 + weight).
// gated and normed are the two outputs of the vLLM function.
class PleGate : public Operator<PleGate> {
 public:
  PleGate(const Tensor key, const Tensor value, const Tensor hidden,
          const Tensor norm_key_w, const Tensor norm_query_w,
          const Tensor norm_conv_w, float eps, Tensor gated, Tensor normed) {
    const auto dtype = hidden.dtype();
    if ((dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
        hidden.ndim() != 2 || value.ndim() != 2 ||
        key.shape() != hidden.shape() || value.size(0) != hidden.size(0) ||
        value.size(1) == 0 || hidden.size(1) == 0 ||
        hidden.size(1) % value.size(1) != 0 || key.stride(1) != 1 ||
        value.stride(1) != 1 || !hidden.IsContiguous() ||
        !gated.IsContiguous() || !normed.IsContiguous() ||
        gated.shape() != hidden.shape() || normed.shape() != hidden.shape() ||
        eps < 0.0f) {
      throw std::invalid_argument(
          "invalid PLE gate shapes, layout, dtype or epsilon");
    }
    for (const auto& weight : {norm_key_w, norm_query_w, norm_conv_w}) {
      if (!weight.IsContiguous() || weight.ndim() != 1 ||
          weight.numel() != hidden.size(1)) {
        throw std::invalid_argument("invalid PLE gate norm weight layout");
      }
    }
    for (const auto& t :
         {key, value, norm_key_w, norm_query_w, norm_conv_w, gated, normed}) {
      if (t.dtype() != dtype || t.device() != hidden.device()) {
        throw std::invalid_argument(
            "PLE gate tensors must share dtype and device");
      }
    }
  }

  virtual void operator()(const Tensor key, const Tensor value,
                          const Tensor hidden, const Tensor norm_key_w,
                          const Tensor norm_query_w, const Tensor norm_conv_w,
                          float eps, Tensor gated, Tensor normed) const = 0;
};

}  // namespace infini::ops
#endif
