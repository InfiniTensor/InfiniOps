#ifndef INFINI_OPS_ILUVATAR_SCALED_MM_W8A8_KERNEL_H_
#define INFINI_OPS_ILUVATAR_SCALED_MM_W8A8_KERNEL_H_

#include <memory>
#include <optional>
#include <utility>

#include "base/scaled_mm_w8a8.h"
#include "native/cuda/iluvatar/ops/i8_gemm/kernel.h"

namespace infini::ops {

template <>
class Operator<ScaledMmW8a8, Device::Type::kIluvatar, 0>
    : public ScaledMmW8a8 {
 public:
  Operator(const Tensor a, const Tensor b, const Tensor a_scales,
           const Tensor b_scales, const std::optional<Tensor> bias,
           const bool trans_weight, Tensor out)
      : ScaledMmW8a8(a, b, a_scales, b_scales, bias, trans_weight, out),
        b_gemm_(trans_weight ? b.T() : b),
        bias_gemm_(ExpandBias(bias, out)),
        gemm_(std::make_unique<Operator<I8Gemm, Device::Type::kIluvatar, 0>>(
            out, a, a_scales, b_gemm_, b_scales, bias_gemm_)) {}

  std::size_t workspace_size_in_bytes() const override {
    return gemm_->workspace_size_in_bytes();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor a, const Tensor b, const Tensor a_scales,
                  const Tensor b_scales, std::optional<Tensor> bias,
                  const bool trans_weight, Tensor out) const override {
    ValidateCallMetadata(a, b, a_scales, b_scales, bias, out);
    gemm_->set_stream(stream_);
    gemm_->set_workspace(workspace_);
    gemm_->set_workspace_size_in_bytes(workspace_size_in_bytes_);
    (*gemm_)(out, a, a_scales, b_gemm_, b_scales, bias_gemm_);
  }

 private:
  static std::optional<Tensor> ExpandBias(const std::optional<Tensor>& bias,
                                           const Tensor out) {
    if (!bias) {
      return std::nullopt;
    }
    return Tensor(const_cast<void *>(bias->data()), {out.size(0), out.size(1)},
                  bias->dtype(), bias->device(), {0, 1});
  }

  Tensor b_gemm_;
  std::optional<Tensor> bias_gemm_;
  std::unique_ptr<Operator<I8Gemm, Device::Type::kIluvatar, 0>> gemm_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_SCALED_MM_W8A8_KERNEL_H_
