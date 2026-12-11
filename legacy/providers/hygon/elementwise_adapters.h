#pragma once

#include <infini/ops/compat/generated.h>
#include "../../../providers/hygon/dtk/add_v2/kernel.h"
#include "../../../providers/hygon/dtk/rms_norm/kernel.h"

namespace infini::ops::compat {
class HygonAddAdapter final : public Add {
public:
  HygonAddAdapter(Tensor input, Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out),
        kernel_(hygon::prepare_add({input, other, out}, input_strides_, other_strides_,
                                   is_input_contiguous_, is_other_contiguous_)) {}
  HygonAddAdapter(Tensor input, Tensor other, Tensor out)
      : HygonAddAdapter(input, other, 1.0, out) {}

  std::size_t workspace_size_in_bytes() const override { return kernel_->workspace_size_in_bytes(); }
  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    kernel_->execute(execution_context(out.device()), {input, other, out}, {alpha});
  }

private:
  std::unique_ptr<sdk::Kernel<contracts::AddV2>> kernel_;
};

class HygonRmsNormAdapter final : public RmsNorm {
public:
  HygonRmsNormAdapter(Tensor input, Tensor weight, float eps, Tensor out)
      : RmsNorm(input, weight, eps, out), kernel_(hygon::prepare_rms_norm({input, weight, out})) {}
  HygonRmsNormAdapter(Tensor input, Tensor weight, Tensor out)
      : HygonRmsNormAdapter(input, weight, 1e-6f, out) {}
  using RmsNorm::operator();

  std::size_t workspace_size_in_bytes() const override { return kernel_->workspace_size_in_bytes(); }
  void operator()(Tensor input, Tensor weight, float eps, Tensor out) const override {
    assert(input.dtype() == out.dtype());
    kernel_->execute(execution_context(out.device()), {input, weight, out}, {eps});
  }

private:
  std::unique_ptr<sdk::Kernel<contracts::RmsNorm>> kernel_;
};
} // namespace infini::ops::compat
