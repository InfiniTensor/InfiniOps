#ifndef INFINI_OPS_ASCEND_TEXT_GATED_RESIDUAL_KERNEL_H_
#define INFINI_OPS_ASCEND_TEXT_GATED_RESIDUAL_KERNEL_H_

#include "aclnnop/aclnn_text_gated_residual.h"
#include "base/text_gated_residual.h"
#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops {

template <>
class Operator<TextGatedResidual, Device::Type::kAscend>
    : public TextGatedResidual {
 public:
  using TextGatedResidual::TextGatedResidual;

  static bool supports(const Tensor x, const Tensor, const Tensor,
                       const std::optional<Tensor>, int64_t,
                       const std::optional<Tensor>, float, Tensor,
                       std::optional<Tensor>) {
    return x.dtype() == DataType::kBFloat16 || x.dtype() == DataType::kFloat16;
  }

  bool capture_safe() const override { return false; }

  void operator()(const Tensor x, const Tensor w_down, const Tensor w_up,
                  const std::optional<Tensor> w_gate, int64_t channels,
                  const std::optional<Tensor> gamma, float eps, Tensor mixed,
                  std::optional<Tensor> inject) const override {
    if (!x.numel()) return;
    using ascend::BuildAclTensor;
    using ascend::qwen4::AclTensorGuard;
    AclTensorGuard input(BuildAclTensor(x)), down(BuildAclTensor(w_down)),
        up(BuildAclTensor(w_up)), gate(w_gate ? BuildAclTensor(*w_gate) : nullptr),
        scale(gamma ? BuildAclTensor(*gamma) : nullptr), out(BuildAclTensor(mixed)),
        inj(inject ? BuildAclTensor(*inject) : nullptr);
    uint64_t bytes = 0;
    aclOpExecutor* exec = nullptr;
    ascend::CheckAcl(aclnnTextGatedResidualGetWorkspaceSize(
                         input, down, up, gate, scale, channels, eps, false,
                         out, inj, nullptr, nullptr, nullptr, &bytes, &exec),
                     "aclnnTextGatedResidualGetWorkspaceSize");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, bytes, "workspace");
    ascend::CheckAcl(aclnnTextGatedResidual(arena.buf, bytes, exec, stream),
                     "aclnnTextGatedResidual");
  }
};

}  // namespace infini::ops
#endif
