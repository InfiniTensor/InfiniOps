#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_layer_norm.h"
#include "base/layer_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out) {}

  ~Operator() = default;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (input.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::qwen4::AclTensorGuard t_in(ascend::BuildAclTensor(input));
    ascend::qwen4::AclTensorGuard t_w(ascend::BuildAclTensor(weight));
    ascend::qwen4::AclTensorGuard t_b(
        bias.has_value() ? ascend::BuildAclTensor(*bias) : nullptr);
    ascend::qwen4::AclTensorGuard t_out(ascend::BuildAclTensor(out));
    int64_t norm_dim = static_cast<int64_t>(input.shape().back());
    ascend::qwen4::AclIntArrayGuard norm_arr(aclCreateIntArray(&norm_dim, 1));

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(
        aclnnLayerNormGetWorkspaceSize(t_in, norm_arr, t_w, t_b,
                                       static_cast<double>(eps), t_out, nullptr,
                                       nullptr, &ws_size, &executor),
        "aclnnLayerNormGetWorkspaceSize");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "workspace");
    ascend::CheckAcl(aclnnLayerNorm(arena.buf, ws_size, executor, stream),
                     "aclnnLayerNorm");
  }
};

}  // namespace infini::ops

#endif
