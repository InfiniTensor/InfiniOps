#ifndef INFINI_OPS_ASCEND_NPU_GROUPED_MATMUL_KERNEL_H_
#define INFINI_OPS_ASCEND_NPU_GROUPED_MATMUL_KERNEL_H_

#include <infini/ops/grouped_weight_layout.h>

#include <algorithm>
#include <stdexcept>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_grouped_matmul_v5.h"
#include "base/npu_grouped_matmul.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<NpuGroupedMatmul, Device::Type::kAscend, 0>
    : public NpuGroupedMatmul {
 public:
  static Tensor Transpose(Tensor w) {
    if (w.ndim() != 3)
      throw std::invalid_argument("expected rank-three grouped weights");
    Tensor::Shape shape{w.shape()};
    Tensor::Strides strides{w.strides()};
    std::swap(shape[1], shape[2]);
    std::swap(strides[1], strides[2]);
    return Tensor(w.data(), shape, w.dtype(), w.device(), strides);
  }
  Operator(const std::vector<Tensor> x, const std::vector<Tensor> weight,
           const std::vector<Tensor> bias, const std::vector<Tensor> scale,
           const std::vector<Tensor> offset,
           const std::vector<Tensor> antiquant_scale,
           const std::vector<Tensor> antiquant_offset,
           const std::vector<Tensor> per_token_scale,
           const std::optional<Tensor> group_list,
           const std::vector<Tensor> activation_input,
           const std::vector<Tensor> activation_quant_scale,
           const std::vector<Tensor> activation_quant_offset,
           const std::optional<int64_t> split_item,
           const std::optional<int64_t> group_type,
           const std::optional<int64_t> group_list_type,
           const std::optional<int64_t> act_type,
           const std::optional<std::vector<int64_t>> tuning_config,
           const std::optional<int64_t> output_dtype,
           const std::optional<int64_t> x_dtype,
           const std::optional<int64_t> weight_dtype,
           const std::optional<int64_t> scale_dtype,
           const std::optional<int64_t> per_token_scale_dtype, Tensor out)
      : Operator(x.at(0), Transpose(weight.at(0)), group_list.value(), out) {
    if (x.size() != 1 || weight.size() != 1 || !bias.empty() ||
        !scale.empty() || !offset.empty() || !antiquant_scale.empty() ||
        !antiquant_offset.empty() || !per_token_scale.empty() ||
        !activation_input.empty() || !activation_quant_scale.empty() ||
        !activation_quant_offset.empty() || split_item != 2 ||
        group_type != 0 || group_list_type != 1 || act_type != 0 ||
        tuning_config || output_dtype || x_dtype || weight_dtype ||
        scale_dtype || per_token_scale_dtype)
      throw std::invalid_argument("unsupported NpuGroupedMatmul configuration");
  }
  void operator()(const std::vector<Tensor> x, const std::vector<Tensor> weight,
                  const std::vector<Tensor> bias,
                  const std::vector<Tensor> scale,
                  const std::vector<Tensor> offset,
                  const std::vector<Tensor> antiquant_scale,
                  const std::vector<Tensor> antiquant_offset,
                  const std::vector<Tensor> per_token_scale,
                  const std::optional<Tensor> group_list,
                  const std::vector<Tensor> activation_input,
                  const std::vector<Tensor> activation_quant_scale,
                  const std::vector<Tensor> activation_quant_offset,
                  const std::optional<int64_t> split_item,
                  const std::optional<int64_t> group_type,
                  const std::optional<int64_t> group_list_type,
                  const std::optional<int64_t> act_type,
                  const std::optional<std::vector<int64_t>> tuning_config,
                  const std::optional<int64_t> output_dtype,
                  const std::optional<int64_t> x_dtype,
                  const std::optional<int64_t> weight_dtype,
                  const std::optional<int64_t> scale_dtype,
                  const std::optional<int64_t> per_token_scale_dtype,
                  Tensor out) const override {
    if (x.size() != 1 || weight.size() != 1 || !bias.empty() ||
        !scale.empty() || !offset.empty() || !antiquant_scale.empty() ||
        !antiquant_offset.empty() || !per_token_scale.empty() ||
        !activation_input.empty() || !activation_quant_scale.empty() ||
        !activation_quant_offset.empty() || split_item != 2 ||
        group_type != 0 || group_list_type != 1 || act_type != 0 ||
        tuning_config || output_dtype || x_dtype || weight_dtype ||
        scale_dtype || per_token_scale_dtype)
      throw std::invalid_argument("unsupported NpuGroupedMatmul configuration");
    (*this)(x.at(0), Transpose(weight.at(0)), group_list.value(), out);
  }

  static bool ValidWeight(const Tensor weight, size_t k, size_t n) {
    if (weight.ndim() == 5) {
      const auto shape =
          PackedBf16ExpertShape(weight.device().type(), weight.size(0), n, k);
      return weight.dtype() == DataType::kBFloat16 && weight.IsContiguous() &&
             !shape.empty() &&
             std::equal(shape.begin(), shape.end(), weight.shape().begin());
    }
    return weight.ndim() == 3 && weight.size(1) == n && weight.size(2) == k &&
           weight.size(0) > 0 && n > 0 && k > 0 &&
           (weight.IsContiguous() ||
            (weight.strides()[1] == 1 &&
             weight.strides()[2] == static_cast<int64_t>(n) &&
             weight.strides()[0] == static_cast<int64_t>(n * k)));
  }

  static ascend::AclTensorCache WeightCache(const Tensor& w) {
    if (w.ndim() != 5)
      return ascend::AclTensorCache(w, /*transpose_last2=*/true);
    Tensor logical{const_cast<void*>(w.data()),
                   {w.size(0), w.size(2) * w.size(3), w.size(1) * w.size(4)},
                   w.dtype(),
                   w.device()};
    return ascend::AclTensorCache(
        logical, /*transpose_last2=*/true,
        std::vector<int64_t>(w.shape().begin(), w.shape().end()),
        ACL_FORMAT_FRACTAL_NZ);
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor group_counts, Tensor out) {
    const auto device = input.device();
    const auto dtype = input.dtype();
    return device.type() == Device::Type::kAscend &&
           (dtype == DataType::kBFloat16 || dtype == DataType::kFloat16) &&
           input.ndim() == 2 && input.IsContiguous() &&
           weight.device() == device && weight.dtype() == dtype &&
           (weight.ndim() == 3 || weight.ndim() == 5) &&
           group_counts.device() == device &&
           group_counts.dtype() == DataType::kInt64 &&
           group_counts.ndim() == 1 && group_counts.IsContiguous() &&
           group_counts.size(0) == weight.size(0) && out.device() == device &&
           out.dtype() == dtype && out.ndim() == 2 && out.IsContiguous() &&
           input.size(0) == out.size(0) &&
           ValidWeight(weight, input.size(1), out.size(1));
  }

  Operator(const Tensor input, const Tensor weight, const Tensor group_counts,
           Tensor out)
      : NpuGroupedMatmul(input, weight, group_counts, out),
        input_(input),
        weight_(WeightCache(weight)),
        counts_(group_counts),
        output_(out) {
    if (!supports(input, weight, group_counts, out)) {
      throw std::invalid_argument(
          "unsupported Ascend NpuGroupedMatmul operands");
    }
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive() || !executor_) return;
    input_.release();
    weight_.release();
    counts_.release();
    output_.release();
    aclDestroyTensorList(input_list_);
    aclDestroyTensorList(weight_list_);
    aclDestroyTensorList(output_list_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const Tensor group_counts, Tensor out) const override {
    if (input.size(0) == 0) return;
    auto* x = input_.get(const_cast<void*>(input.data()));
    auto* w = weight_.get(const_cast<void*>(weight.data()));
    auto* counts = counts_.get(const_cast<void*>(group_counts.data()));
    auto* y = output_.get(out.data());
    if (!executor_) {
      const aclTensor* inputs[]{x};
      const aclTensor* weights[]{w};
      const aclTensor* outputs[]{y};
      input_list_ = aclCreateTensorList(inputs, 1);
      weight_list_ = aclCreateTensorList(weights, 1);
      output_list_ = aclCreateTensorList(outputs, 1);
      constexpr int64_t kSingleOutput = 2;
      constexpr int64_t kGroupAlongRows = 0;
      constexpr int64_t kCounts = 1;
      ascend::CheckAcl(
          aclnnGroupedMatmulV5GetWorkspaceSize(
              input_list_, weight_list_, nullptr, nullptr, nullptr, nullptr,
              nullptr, nullptr, counts, nullptr, nullptr, nullptr,
              kSingleOutput, kGroupAlongRows, kCounts, 0, nullptr, output_list_,
              nullptr, nullptr, &workspace_size_, &executor_),
          "NpuGroupedMatmul workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                       "NpuGroupedMatmul repeatable executor");
    } else {
      // AclTensorCache updates the existing list members in place.
      ascend::CheckAcl(
          aclSetInputTensorAddr(executor_, 8, counts,
                                const_cast<void*>(group_counts.data())),
          "NpuGroupedMatmul counts address update");
    }
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "moe_grouped_matmul");
    ascend::CheckAcl(
        aclnnGroupedMatmulV5(arena.buf, workspace_size_, executor_, stream),
        "NpuGroupedMatmul execution");
  }

 private:
  mutable ascend::AclTensorCache input_;
  mutable ascend::AclTensorCache weight_;
  mutable ascend::AclTensorCache counts_;
  mutable ascend::AclTensorCache output_;
  mutable aclTensorList* input_list_ = nullptr;
  mutable aclTensorList* weight_list_ = nullptr;
  mutable aclTensorList* output_list_ = nullptr;
  mutable uint64_t workspace_size_ = 0;
  mutable aclOpExecutor* executor_ = nullptr;
};

}  // namespace infini::ops

#endif
