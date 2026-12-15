#pragma once

#include <memory>
#include <stdexcept>

#include "aclnnop/aclnn_moe_init_routing_v3.h"
#include "base/moe_local_dispatch.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<MoeLocalDispatch, Device::Type::kAscend, 0>
    : public MoeLocalDispatch {
 public:
  Operator(const Tensor tokens, const Tensor ids, int64_t expert_count,
           int64_t first_expert, Tensor expanded, Tensor indices, Tensor counts)
      : MoeLocalDispatch(tokens, ids, expert_count, first_expert, expanded,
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
        counts.size(0) == 0 ||
        first_expert + static_cast<int64_t>(counts.size(0)) > expert_count ||
        expanded.dtype() != tokens.dtype() ||
        expanded.shape() != Tensor::Shape{ids.numel(), tokens.size(1)} ||
        indices.numel() != ids.numel() || !tokens.IsContiguous() ||
        !ids.IsContiguous() || ids.device() != tokens.device() ||
        !expanded.IsContiguous() || expanded.device() != tokens.device() ||
        !indices.IsContiguous() || indices.device() != tokens.device() ||
        !counts.IsContiguous() || counts.device() != tokens.device()) {
      throw std::invalid_argument(
          "unsupported Ascend MoeLocalDispatch operands");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor tokens, const Tensor ids, int64_t expert_count,
                  int64_t first_expert, Tensor expanded, Tensor indices,
                  Tensor counts) const override {
    auto* tokens_desc = tokens_.get(const_cast<void*>(tokens.data()));
    auto* ids_desc = ids_.get(const_cast<void*>(ids.data()));
    auto* expanded_desc = expanded_.get(const_cast<void*>(expanded.data()));
    auto* indices_desc = indices_.get(const_cast<void*>(indices.data()));
    auto* counts_desc = counts_.get(const_cast<void*>(counts.data()));
    // V3 requires a scale descriptor even when quantization is disabled.
    auto stream = static_cast<aclrtStream>(stream_);
    auto& scratch = ascend::GetWorkspacePool().Ensure(
        stream, ids.numel() * sizeof(float), "moe_local_scale");
    ascend::AclTensorCache scales({static_cast<int64_t>(ids.numel())},
                                  ACL_FLOAT, scratch.buf);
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
                         scales.get(scratch.buf), &bytes, &executor),
                     "MoeLocalDispatch workspace query");

    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, bytes, "moe_local_dispatch");
    ascend::CheckAcl(aclnnMoeInitRoutingV3(arena.buf, bytes, executor, stream),
                     "MoeLocalDispatch execution");
  }

 private:
  mutable ascend::AclTensorCache tokens_;
  mutable ascend::AclTensorCache ids_;
  mutable ascend::AclTensorCache expanded_;
  mutable ascend::AclTensorCache indices_;
  mutable ascend::AclTensorCache counts_;
};

}  // namespace infini::ops
