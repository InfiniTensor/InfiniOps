#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_layer_norm.h"
#include "base/layer_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out) {
    assert(input.ndim() >= 1 && "`LayerNorm` requires rank >= 1 input");
    assert(input.shape() == out.shape() &&
           "`LayerNorm` input and output shapes must match");
    assert(input.dtype() == out.dtype() && input.dtype() == weight.dtype() &&
           "`LayerNorm` input, weight and output dtypes must match");
    assert(input.device() == out.device() &&
           "`LayerNorm` input and output devices must match");
    if (bias.has_value()) {
      assert(bias->dtype() == input.dtype() &&
             "`LayerNorm` bias dtype must match input dtype");
      assert(bias->device() == input.device() &&
             "`LayerNorm` bias device must match input device");
    }
    assert(input.IsContiguous() && out.IsContiguous() &&
           "`LayerNorm` Ascend provider requires contiguous tensors");
  }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);

    auto* t_input = ascend::BuildAclTensor(input);
    auto* t_weight = ascend::BuildAclTensor(weight);
    aclTensor* t_bias =
        bias.has_value() ? ascend::BuildAclTensor(*bias) : nullptr;
    auto* t_out = ascend::BuildAclTensor(out);
    if (!t_input || !t_weight || !t_out || (bias.has_value() && !t_bias)) {
      FreeTensors(t_input, t_weight, t_bias, t_out, nullptr);
      std::fprintf(stderr,
                   "%s:%d (%s): `LayerNorm` failed to create ACL tensor.\n",
                   __FILE__, __LINE__, __func__);
      assert(false && "`LayerNorm` failed to create ACL tensor");
      std::abort();
    }

    std::vector<int64_t> normalized_shape(weight.shape().begin(),
                                          weight.shape().end());
    auto* shape =
        aclCreateIntArray(normalized_shape.data(), normalized_shape.size());
    if (!shape) {
      FreeTensors(t_input, t_weight, t_bias, t_out, nullptr);
      std::fprintf(stderr,
                   "%s:%d (%s): `LayerNorm` failed to create shape array.\n",
                   __FILE__, __LINE__, __func__);
      assert(false && "`LayerNorm` failed to create shape array");
      std::abort();
    }

    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    auto status = aclnnLayerNormGetWorkspaceSize(
        t_input, shape, t_weight, t_bias, static_cast<double>(eps), t_out,
        nullptr, nullptr, &workspace_size, &executor);
    if (status != ACL_SUCCESS) {
      FreeTensors(t_input, t_weight, t_bias, t_out, shape);
      std::fprintf(stderr, "%s:%d (%s): `LayerNorm` workspace query failed.\n",
                   __FILE__, __LINE__, __func__);
      assert(false && "`LayerNorm` workspace query failed");
      std::abort();
    }
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    status = aclnnLayerNorm(arena.buf, workspace_size, executor, stream);
    if (status != ACL_SUCCESS) {
      FreeTensors(t_input, t_weight, t_bias, t_out, shape);
      std::fprintf(stderr, "%s:%d (%s): `LayerNorm` execution failed.\n",
                   __FILE__, __LINE__, __func__);
      assert(false && "`LayerNorm` execution failed");
      std::abort();
    }
    // The descriptors were allocated per call; wait for the stream before
    // releasing them because CANN may still reference their metadata.
    auto sync_status = aclrtSynchronizeStream(stream);
    FreeTensors(t_input, t_weight, t_bias, t_out, shape);
    ascend::CheckAcl(sync_status, "LayerNorm stream completion");
  }

 private:
  static void FreeTensors(aclTensor* input, aclTensor* weight, aclTensor* bias,
                          aclTensor* out, aclIntArray* shape) {
    if (input) aclDestroyTensor(input);
    if (weight) aclDestroyTensor(weight);
    if (bias) aclDestroyTensor(bias);
    if (out) aclDestroyTensor(out);
    if (shape) aclDestroyIntArray(shape);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
