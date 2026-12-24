#ifndef INFINI_OPS_ASCEND_GELU_KERNEL_H_
#define INFINI_OPS_ASCEND_GELU_KERNEL_H_

#include <cstdint>
#include <string>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_gelu_v2.h"
#include "base/gelu.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kAscend> : public Gelu {
 public:
  Operator(const Tensor input, const std::string approximate, Tensor out)
      : Gelu(input, approximate, out) {}

  ~Operator() = default;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    if (input.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::qwen4::AclTensorGuard t_in(ascend::BuildAclTensor(input));
    ascend::qwen4::AclTensorGuard t_out(ascend::BuildAclTensor(out));
    const int64_t approx = (approximate == "tanh") ? 1 : 0;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(
        aclnnGeluV2GetWorkspaceSize(t_in, approx, t_out, &ws_size, &executor),
        "aclnnGeluV2GetWorkspaceSize");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "workspace");
    ascend::CheckAcl(aclnnGeluV2(arena.buf, ws_size, executor, stream),
                     "aclnnGeluV2");
  }
};

}  // namespace infini::ops

#endif
