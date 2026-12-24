#ifndef INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_convolution.h"
#include "base/convolution.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kAscend> : public Convolution {
 public:
  Operator(const Tensor input, const Tensor weight, std::optional<Tensor> bias,
           const std::vector<int64_t> stride,
           const std::vector<int64_t> padding,
           const std::vector<int64_t> dilation, const bool transposed,
           const std::vector<int64_t> output_padding, const int64_t groups,
           Tensor out)
      : Convolution(input, weight, bias, stride, padding, dilation, transposed,
                    output_padding, groups, out) {}

  ~Operator() = default;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias,
                  const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  const std::vector<int64_t> dilation, const bool transposed,
                  const std::vector<int64_t> output_padding,
                  const int64_t groups, Tensor out) const override {
    if (input.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::qwen4::AclTensorGuard t_in(ascend::BuildAclTensor(input));
    ascend::qwen4::AclTensorGuard t_w(ascend::BuildAclTensor(weight));
    ascend::qwen4::AclTensorGuard t_b(
        bias.has_value() ? ascend::BuildAclTensor(*bias) : nullptr);
    ascend::qwen4::AclTensorGuard t_out(ascend::BuildAclTensor(out));

    ascend::qwen4::AclIntArrayGuard stride_arr(
        aclCreateIntArray(stride.data(), stride.size()));
    ascend::qwen4::AclIntArrayGuard padding_arr(
        aclCreateIntArray(padding.data(), padding.size()));
    ascend::qwen4::AclIntArrayGuard dilation_arr(
        aclCreateIntArray(dilation.data(), dilation.size()));
    ascend::qwen4::AclIntArrayGuard out_pad_arr(
        aclCreateIntArray(output_padding.data(), output_padding.size()));

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(
        aclnnConvolutionGetWorkspaceSize(
            t_in, t_w, t_b, stride_arr, padding_arr, dilation_arr, transposed,
            out_pad_arr, groups, t_out, 0, &ws_size, &executor),
        "aclnnConvolutionGetWorkspaceSize");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "workspace");
    ascend::CheckAcl(aclnnConvolution(arena.buf, ws_size, executor, stream),
                     "aclnnConvolution");
  }
};

}  // namespace infini::ops

#endif
