#pragma once

#include <memory>
#include <stdexcept>

#include "aclnnop/aclnn_moe_finalize_routing_v2.h"
#include "base/npu_moe_finalize_routing.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<NpuMoeFinalizeRouting, Device::Type::kAscend, 0>
    : public NpuMoeFinalizeRouting {
 public:
  static Tensor Rows(Tensor x, const std::optional<Tensor>& scores) {
    if (!scores || scores->ndim() != 2 || x.ndim() != 2 ||
        x.size(0) != scores->numel() || !x.IsContiguous())
      throw std::invalid_argument("invalid finalize routing rows");
    return Tensor(x.data(),
                  Tensor::Shape{scores->size(0), scores->size(1), x.size(1)},
                  x.dtype(), x.device());
  }
  Operator(const Tensor expanded_permuted_rows,
           const std::optional<Tensor> skip1, const std::optional<Tensor> skip2,
           const std::optional<Tensor> bias, const std::optional<Tensor> scales,
           const Tensor expanded_src_to_dst_row,
           const std::optional<Tensor> export_for_source_row,
           const std::optional<int64_t> drop_pad_mode,
           const std::optional<int64_t> k, Tensor out)
      : Operator(Rows(expanded_permuted_rows, scales), expanded_src_to_dst_row,
                 scales.value(), out) {
    if (skip1 || skip2 || bias || export_for_source_row || drop_pad_mode != 3 ||
        (k && *k != static_cast<int64_t>(scales.value().size(1))))
      throw std::invalid_argument(
          "unsupported NpuMoeFinalizeRouting configuration");
  }
  void operator()(const Tensor expanded_permuted_rows,
                  const std::optional<Tensor> skip1,
                  const std::optional<Tensor> skip2,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> scales,
                  const Tensor expanded_src_to_dst_row,
                  const std::optional<Tensor> export_for_source_row,
                  const std::optional<int64_t> drop_pad_mode,
                  const std::optional<int64_t> k, Tensor out) const override {
    if (skip1 || skip2 || bias || export_for_source_row || drop_pad_mode != 3 ||
        (k && *k != static_cast<int64_t>(scales.value().size(1))))
      throw std::invalid_argument(
          "unsupported NpuMoeFinalizeRouting configuration");
    (*this)(Rows(expanded_permuted_rows, scales), expanded_src_to_dst_row,
            scales.value(), out);
  }

  Operator(const Tensor projected, const Tensor indices, const Tensor scores,
           Tensor out)
      : NpuMoeFinalizeRouting(projected, indices, scores, out),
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
          "unsupported Ascend NpuMoeFinalizeRouting operands");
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
        "NpuMoeFinalizeRouting workspace query");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, bytes, "moe_local_combine");
    ascend::CheckAcl(
        aclnnMoeFinalizeRoutingV2(arena.buf, bytes, executor, stream),
        "NpuMoeFinalizeRouting execution");
  }

 private:
  mutable ascend::AclTensorCache projected_;
  mutable ascend::AclTensorCache indices_;
  mutable ascend::AclTensorCache scores_;
  mutable ascend::AclTensorCache out_;
};

}  // namespace infini::ops
