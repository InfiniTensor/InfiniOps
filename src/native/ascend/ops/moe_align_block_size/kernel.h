#ifndef INFINI_OPS_ASCEND_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <optional>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_moe_map_ids.h"
#include "base/moe_align_block_size.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<MoeAlignBlockSize, Device::Type::kAscend>
    : public MoeAlignBlockSize {
 public:
  Operator(const Tensor topk_ids, const std::optional<Tensor> expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad)
      : MoeAlignBlockSize(topk_ids, expert_map, num_experts, block_size,
                          sorted_token_ids, experts_ids, num_tokens_post_pad) {}

  bool capture_safe() const override { return true; }

 protected:
  void Run(const Tensor topk_ids,
           const std::optional<Tensor> maybe_expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad) const override {
    (void)num_experts;
    (void)block_size;
    (void)experts_ids;
    (void)num_tokens_post_pad;
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t numel = static_cast<int64_t>(topk_ids.numel());
    if (numel == 0) return;

    const bool ids_ok = (topk_ids.dtype() == DataType::kInt32 ||
                         topk_ids.dtype() == DataType::kInt64) &&
                        topk_ids.IsContiguous();
    const bool emap_ok =
        !maybe_expert_map.has_value() ||
        ((maybe_expert_map->dtype() == DataType::kInt32 ||
          maybe_expert_map->dtype() == DataType::kInt64) &&
         maybe_expert_map->IsContiguous() && maybe_expert_map->numel() <= 1024);

    if (ids_ok && emap_ok) {
      const int64_t num_tiles = (numel + 63) / 64;
      const uint32_t block_dim =
          static_cast<uint32_t>(std::min<int64_t>(48, num_tiles));
      const auto ret = aclrtlaunch_qwen4_moe_map_ids(
          block_dim, stream, const_cast<void*>(topk_ids.data()),
          maybe_expert_map.has_value()
              ? const_cast<void*>(maybe_expert_map->data())
              : nullptr,
          sorted_token_ids.data(), numel,
          maybe_expert_map.has_value()
              ? static_cast<int64_t>(maybe_expert_map->numel())
              : 0,
          maybe_expert_map.has_value() ? 1 : 0,
          (topk_ids.dtype() == DataType::kInt32) ? 1 : 0,
          (maybe_expert_map.has_value() &&
           maybe_expert_map->dtype() == DataType::kInt32)
              ? 1
              : 0);
      ascend::CheckAcl(ret, "qwen4_moe_map_ids execution");
      return;
    }

    auto t_dst = ascend::qwen4::MakeContigTensor({numel}, ACL_INT32,
                                                 sorted_token_ids.data());
    if (maybe_expert_map.has_value()) {
      auto t_emap = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(maybe_expert_map->numel())},
          ascend::ToAclDtype(maybe_expert_map->dtype()),
          const_cast<void*>(maybe_expert_map->data()));
      auto t_idx = ascend::qwen4::MakeContigTensor(
          {numel}, ascend::ToAclDtype(topk_ids.dtype()),
          const_cast<void*>(topk_ids.data()));
      if (maybe_expert_map->dtype() == DataType::kInt32) {
        ascend::qwen4::RunIndexSelect(t_emap, 0, t_idx, t_dst, stream);
      } else {
        const size_t tmp_b = ascend::qwen4::Align256(
            static_cast<size_t>(numel) * sizeof(int64_t));
        auto& tmp = ascend::GetWorkspacePool().Ensure(stream, tmp_b, "qwen4_tmp");
        auto t_sel = ascend::qwen4::MakeContigTensor(
            {numel}, ascend::ToAclDtype(maybe_expert_map->dtype()), tmp.buf);
        ascend::qwen4::RunIndexSelect(t_emap, 0, t_idx, t_sel, stream);
        ascend::qwen4::RunCast(t_sel, ACL_INT32, t_dst, stream);
      }
    } else {
      auto t_src = ascend::qwen4::MakeContigTensor(
          {numel}, ascend::ToAclDtype(topk_ids.dtype()),
          const_cast<void*>(topk_ids.data()));
      if (topk_ids.dtype() == DataType::kInt32) {
        ascend::qwen4::RunCopy(t_dst, t_src, stream);
      } else {
        ascend::qwen4::RunCast(t_src, ACL_INT32, t_dst, stream);
      }
    }
  }
};

}  // namespace infini::ops

#endif
