#ifndef INFINI_OPS_HYGON_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_HYGON_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <optional>

#include "base/moe_align_block_size.h"

namespace infini::ops {

template <>
class Operator<MoeAlignBlockSize, Device::Type::kHygon, 0>
    : public MoeAlignBlockSize {
 public:
  Operator(const Tensor topk_ids, const std::optional<Tensor> expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad);

  using MoeAlignBlockSize::operator();

  size_t workspace_size_in_bytes() const override {
    // One exclusive offset per local expert, plus a sentinel.
    return ((numel_ >= 64 && numel_ <= 4096) ||
            (numel_ >= 32 && numel_ <= 32768 && num_experts_ == 128 &&
             block_size_ == 16)) &&
                   num_experts_ <= 256 && block_size_ <= 64
               ? (num_experts_ + 1) * sizeof(int32_t)
               : 0;
  }

  bool capture_safe() const override { return true; }

 protected:
  void Run(const Tensor topk_ids, const std::optional<Tensor> maybe_expert_map,
           const int64_t num_experts, const int64_t block_size,
           Tensor sorted_token_ids, Tensor experts_ids,
           Tensor num_tokens_post_pad) const override;

 private:
  int device_index_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_HYGON_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
