#pragma once

#include <memory>
#include <stdexcept>

#include "aclnnop/aclnn_moe_finalize_routing_v2.h"
#include "base/moe_local_combine.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<MoeLocalCombine, Device::Type::kAscend, 0>
    : public MoeLocalCombine {
 public:
  Operator(const Tensor projected, const Tensor indices, const Tensor scores,
           Tensor out)
      : MoeLocalCombine(projected, indices, scores, out),
        projected_(projected),
        indices_(indices),
        scores_(scores),
        out_(out) {
    if (projected.device().type() != Device::Type::kAscend ||
        projected.dtype() != DataType::kBFloat16 || indices.ndim() != 1 ||
        indices.dtype() != DataType::kInt32 || projected.ndim() != 3 ||
        scores.ndim() != 2 || scores.dtype() != DataType::kFloat32 ||
        out.dtype() != projected.dtype() ||
        out.shape() != Tensor::Shape{scores.size(0), projected.size(2)} ||
        indices.numel() != scores.numel() ||
        projected.size(0) * projected.size(1) != scores.numel() ||
        !projected.IsContiguous() || !indices.IsContiguous() ||
        indices.device() != projected.device() || !scores.IsContiguous() ||
        scores.device() != projected.device() || !out.IsContiguous() ||
        out.device() != projected.device()) {
      throw std::invalid_argument(
          "unsupported Ascend MoeLocalCombine operands");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor projected, const Tensor indices,
                  const Tensor scores, Tensor out) const override {
    auto* projected_desc = projected_.get(const_cast<void*>(projected.data()));
    auto* indices_desc = indices_.get(const_cast<void*>(indices.data()));
    auto* scores_desc = scores_.get(const_cast<void*>(scores.data()));
    auto* out_desc = out_.get(const_cast<void*>(out.data()));
    // Mode 3 consumes row-major indices and skips the -1 entries.
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(
        aclnnMoeFinalizeRoutingV2GetWorkspaceSize(
            projected_desc, indices_desc, nullptr, nullptr, nullptr,
            scores_desc, nullptr, 3, out_desc, &bytes, &executor),
        "MoeLocalCombine workspace query");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, bytes, "moe_local_combine");
    ascend::CheckAcl(
        aclnnMoeFinalizeRoutingV2(arena.buf, bytes, executor, stream),
        "MoeLocalCombine execution");
  }

 private:
  mutable ascend::AclTensorCache projected_;
  mutable ascend::AclTensorCache indices_;
  mutable ascend::AclTensorCache scores_;
  mutable ascend::AclTensorCache out_;
};

}  // namespace infini::ops
