#pragma once

#include <memory>
#include <stdexcept>

#include "aclnnop/aclnn_moe_init_routing_v3.h"
#include "base/npu_moe_init_routing_v2.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<NpuMoeInitRoutingV2, Device::Type::kAscend, 0>
    : public NpuMoeInitRoutingV2 {
 public:
  Operator(const Tensor x, const Tensor expert_idx,
           const std::optional<Tensor> scale,
           const std::optional<Tensor> offset, const int64_t active_num,
           const int64_t expert_capacity, const int64_t expert_num,
           const int64_t drop_pad_mode, const int64_t expert_tokens_num_type,
           const bool expert_tokens_num_flag, const int64_t quant_mode,
           const std::vector<int64_t> active_expert_range,
           const int64_t row_idx_type, const std::optional<int64_t> x_dtype,
           Tensor expanded, Tensor indices, Tensor counts,
           Tensor expanded_scale)
      : Operator(x, expert_idx, expert_num, active_expert_range.at(0), expanded,
                 indices, counts) {
    if (scale || offset ||
        active_num != static_cast<int64_t>(expert_idx.numel()) ||
        expert_capacity != 0 || drop_pad_mode != 0 ||
        expert_tokens_num_type != 1 || !expert_tokens_num_flag ||
        quant_mode != -1 || active_expert_range.size() != 2 ||
        active_expert_range[0] < 0 ||
        active_expert_range[1] < active_expert_range[0] ||
        active_expert_range[1] - active_expert_range[0] !=
            static_cast<int64_t>(counts.numel()) ||
        row_idx_type || x_dtype ||
        expanded_scale.dtype() != DataType::kFloat32 ||
        expanded_scale.device() != x.device() ||
        !expanded_scale.IsContiguous() ||
        expanded_scale.shape() != Tensor::Shape{expert_idx.numel()})
      throw std::invalid_argument(
          "unsupported NpuMoeInitRoutingV2 configuration");
  }
  void operator()(const Tensor x, const Tensor expert_idx,
                  const std::optional<Tensor> scale,
                  const std::optional<Tensor> offset, const int64_t active_num,
                  const int64_t expert_capacity, const int64_t expert_num,
                  const int64_t drop_pad_mode,
                  const int64_t expert_tokens_num_type,
                  const bool expert_tokens_num_flag, const int64_t quant_mode,
                  const std::vector<int64_t> active_expert_range,
                  const int64_t row_idx_type,
                  const std::optional<int64_t> x_dtype, Tensor expanded,
                  Tensor indices, Tensor counts,
                  Tensor expanded_scale) const override {
    if (scale || offset ||
        active_num != static_cast<int64_t>(expert_idx.numel()) ||
        expert_capacity != 0 || drop_pad_mode != 0 ||
        expert_tokens_num_type != 1 || !expert_tokens_num_flag ||
        quant_mode != -1 || active_expert_range.size() != 2 ||
        active_expert_range[0] < 0 ||
        active_expert_range[1] < active_expert_range[0] ||
        active_expert_range[1] - active_expert_range[0] !=
            static_cast<int64_t>(counts.numel()) ||
        row_idx_type || x_dtype ||
        expanded_scale.dtype() != DataType::kFloat32 ||
        expanded_scale.device() != x.device() ||
        !expanded_scale.IsContiguous() ||
        expanded_scale.shape() != Tensor::Shape{expert_idx.numel()})
      throw std::invalid_argument(
          "unsupported NpuMoeInitRoutingV2 configuration");
    Run(x, expert_idx, expert_num, active_expert_range.at(0), expanded, indices,
        counts, expanded_scale.data());
  }

  Operator(const Tensor tokens, const Tensor ids, int64_t expert_count,
           int64_t first_expert, Tensor expanded, Tensor indices, Tensor counts)
      : NpuMoeInitRoutingV2(tokens, ids, expert_count, first_expert, expanded,
                            indices, counts),
        tokens_(tokens),
        ids_(ids),
        expanded_(expanded),
        indices_(indices),
        counts_(counts) {
    if (tokens.device().type() != Device::Type::kAscend ||
        tokens.dtype() != DataType::kBFloat16 || indices.ndim() != 1 ||
        indices.dtype() != DataType::kInt32 || tokens.ndim() != 2 ||
        ids.ndim() != 2 || counts.ndim() != 1 ||
        ids.dtype() != DataType::kInt32 || counts.dtype() != DataType::kInt64 ||
        tokens.size(0) != ids.size(0) || first_expert < 0 ||
        counts.size(0) == 0 || ids.numel() == 0 || tokens.size(1) == 0 ||
        expert_count < first_expert ||
        counts.size(0) > static_cast<size_t>(expert_count - first_expert) ||
        expanded.dtype() != tokens.dtype() ||
        expanded.shape() != Tensor::Shape{ids.numel(), tokens.size(1)} ||
        indices.numel() != ids.numel() || !tokens.IsContiguous() ||
        !ids.IsContiguous() || ids.device() != tokens.device() ||
        !expanded.IsContiguous() || expanded.device() != tokens.device() ||
        !indices.IsContiguous() || indices.device() != tokens.device() ||
        !counts.IsContiguous() || counts.device() != tokens.device()) {
      throw std::invalid_argument(
          "unsupported Ascend NpuMoeInitRoutingV2 operands");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor tokens, const Tensor ids, int64_t expert_count,
                  int64_t first_expert, Tensor expanded, Tensor indices,
                  Tensor counts) const override {
    auto& scratch = ascend::GetWorkspacePool().Ensure(
        static_cast<aclrtStream>(stream_), ids.numel() * sizeof(float),
        "moe_local_scale");
    Run(tokens, ids, expert_count, first_expert, expanded, indices, counts,
        scratch.buf);
  }

 private:
  void Run(const Tensor tokens, const Tensor ids, int64_t expert_count,
           int64_t first_expert, Tensor expanded, Tensor indices, Tensor counts,
           void* scale_data) const {
    auto* tokens_desc = tokens_.get(const_cast<void*>(tokens.data()));
    auto* ids_desc = ids_.get(const_cast<void*>(ids.data()));
    auto* expanded_desc = expanded_.get(const_cast<void*>(expanded.data()));
    auto* indices_desc = indices_.get(const_cast<void*>(indices.data()));
    auto* counts_desc = counts_.get(const_cast<void*>(counts.data()));
    // V3 requires a scale descriptor even when quantization is disabled.
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::AclTensorCache scales({static_cast<int64_t>(ids.numel())},
                                  ACL_FLOAT, scale_data);
    // Gather indices are -1 for experts outside this rank's interval.
    int64_t range[] = {first_expert,
                       first_expert + static_cast<int64_t>(counts.size(0))};
    std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> active(
        aclCreateIntArray(range, 2), aclDestroyIntArray);
    if (!active) throw std::runtime_error("cannot create expert range");
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(aclnnMoeInitRoutingV3GetWorkspaceSize(
                         tokens_desc, ids_desc, nullptr, nullptr, ids.numel(),
                         0, expert_count, 0, 1, true, -1, active.get(), 0,
                         expanded_desc, indices_desc, counts_desc,
                         scales.get(scale_data), &bytes, &executor),
                     "NpuMoeInitRoutingV2 workspace query");

    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, bytes, "moe_local_dispatch");
    ascend::CheckAcl(aclnnMoeInitRoutingV3(arena.buf, bytes, executor, stream),
                     "NpuMoeInitRoutingV2 execution");
  }

 private:
  mutable ascend::AclTensorCache tokens_;
  mutable ascend::AclTensorCache ids_;
  mutable ascend::AclTensorCache expanded_;
  mutable ascend::AclTensorCache indices_;
  mutable ascend::AclTensorCache counts_;
};

}  // namespace infini::ops
