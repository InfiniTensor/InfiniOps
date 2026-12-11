#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>
#include <stdexcept>

namespace infini::ops::cuda_style {
class ReluOverlap {
public:
  ReluOverlap(const Tensor &input, const Tensor &out)
      : same_layout_(input.strides() == out.strides()) {
    if (out.numel()) {
      span(input, input_shift_, input_bytes_);
      span(out, out_shift_, out_bytes_);
    }
  }

  // The contract has validated the ranges. A prepared shape can be rebound
  // to different addresses, so the overlap decision belongs to execution.
  bool needs_snapshot(const Tensor &input, const Tensor &out) const {
    if (!input_bytes_)
      return false;
    const auto input_address = reinterpret_cast<std::uintptr_t>(input.data());
    const auto out_address = reinterpret_cast<std::uintptr_t>(out.data());
    if (input_address == out_address && same_layout_)
      return false;
    const auto src = input_address - input_shift_;
    const auto dst = out_address - out_shift_;
    return src <= dst ? dst - src < input_bytes_ : src - dst < out_bytes_;
  }

private:
  // Frozen interfaces also accept reversed views. Cache their byte envelopes
  // during preparation so rebinding needs only address arithmetic.
  static void span(const Tensor &tensor, std::size_t &shift, std::size_t &bytes) {
    std::size_t before = 0, after = 0;
    for (Tensor::Size i = 0; i < tensor.ndim(); ++i) {
      const auto stride = tensor.stride(i);
      const auto magnitude = stride < 0
          ? static_cast<std::size_t>(-(stride + 1)) + 1
          : static_cast<std::size_t>(stride);
      auto &extent = stride < 0 ? before : after;
      if (!rules::unary_detail::extend_span(extent, tensor.size(i) - 1, magnitude))
        throw std::invalid_argument("ReLU storage span exceeds address range");
    }
    const auto limit = rules::unary_detail::max_span;
    const auto element_bytes = tensor.element_size();
    if (after == limit || before > limit - after - 1 ||
        before + after + 1 > limit / element_bytes)
      throw std::invalid_argument("ReLU storage span exceeds address range");
    shift = before * element_bytes;
    bytes = (before + after + 1) * element_bytes;
  }

  bool same_layout_;
  std::size_t input_shift_ = 0, out_shift_ = 0;
  std::size_t input_bytes_ = 0;
  std::size_t out_bytes_ = 0;
};
} // namespace infini::ops::cuda_style
