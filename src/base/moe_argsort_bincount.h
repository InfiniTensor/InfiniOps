#ifndef INFINI_OPS_BASE_MOE_ARGSORT_BINCOUNT_H_
#define INFINI_OPS_BASE_MOE_ARGSORT_BINCOUNT_H_

#include <cstdint>
#include <functional>
#include <limits>

#include "operator.h"

namespace infini::ops {

// Custom count-based counterpart of vLLM's `moe_align_block_size` with
// `block_size == 1` and no block padding. Besides the expert-sorted flat token
// order it returns the per-expert token counts and the inverse permutation that
// the count-based grouped GEMM providers (`W4a8GroupGemm`, `W8a8GroupGemm`) and
// `MoeExpandInput` consume on this stack.
class MoeArgsortBincount : public Operator<MoeArgsortBincount> {
 public:
  MoeArgsortBincount(const Tensor topk_ids, const int64_t num_experts,
                     Tensor tokens_per_experts, Tensor sorted_indices,
                     Tensor inv_pos)
      : topk_ids_metadata_{topk_ids},
        tokens_per_experts_metadata_{tokens_per_experts},
        sorted_indices_metadata_{sorted_indices},
        inv_pos_metadata_{inv_pos},
        numel_{topk_ids.numel()},
        num_experts_{num_experts},
        device_index_{topk_ids.device().index()} {
    Validate(topk_ids, tokens_per_experts, sorted_indices, inv_pos);
  }

  virtual void operator()(const Tensor topk_ids, const int64_t num_experts,
                          Tensor tokens_per_experts, Tensor sorted_indices,
                          Tensor inv_pos) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor topk_ids, const int64_t num_experts,
                            const Tensor tokens_per_experts,
                            const Tensor sorted_indices,
                            const Tensor inv_pos) const {
    assert(num_experts == num_experts_ &&
           "`MoeArgsortBincount` attributes changed after descriptor creation");
    const std::equal_to<Tensor> same_metadata;
    const auto matches =
        same_metadata(topk_ids_metadata_, topk_ids) &&
        same_metadata(tokens_per_experts_metadata_, tokens_per_experts) &&
        same_metadata(sorted_indices_metadata_, sorted_indices) &&
        same_metadata(inv_pos_metadata_, inv_pos);
    assert(matches &&
           "`MoeArgsortBincount` call metadata must match descriptor");
  }

  Tensor::Size numel_{0};

  int64_t num_experts_{0};

  int device_index_{0};

  Tensor topk_ids_metadata_;

  Tensor tokens_per_experts_metadata_;

  Tensor sorted_indices_metadata_;

  Tensor inv_pos_metadata_;

 private:
  void Validate(const Tensor topk_ids, const Tensor tokens_per_experts,
                const Tensor sorted_indices, const Tensor inv_pos) const {
    assert(topk_ids.ndim() == 2 && topk_ids.IsContiguous() &&
           "`MoeArgsortBincount` requires a contiguous 2D `topk_ids`");
    assert(topk_ids.dtype() == DataType::kInt32 &&
           "`MoeArgsortBincount` requires int32 `topk_ids`");
    assert(num_experts_ > 0 && num_experts_ < 1024 &&
           "`MoeArgsortBincount` requires `num_experts` in [1, 1023]");
    assert(numel_ <=
               static_cast<Tensor::Size>(std::numeric_limits<int32_t>::max()) &&
           "`MoeArgsortBincount` requires int32-addressable token indices");

    const auto is_int32_vector = [&](const Tensor tensor) {
      return tensor.ndim() == 1 && tensor.numel() == numel_ &&
             tensor.dtype() == DataType::kInt32 && tensor.IsContiguous();
    };
    assert(tokens_per_experts.ndim() == 1 &&
               tokens_per_experts.numel() ==
                   static_cast<Tensor::Size>(num_experts_) &&
               tokens_per_experts.dtype() == DataType::kInt32 &&
               tokens_per_experts.IsContiguous() &&
               "`MoeArgsortBincount` requires int32 `tokens_per_experts` of "
               "shape `[num_experts]`");
    assert(is_int32_vector(sorted_indices) &&
           "`MoeArgsortBincount` requires int32 `sorted_indices` of shape "
           "`[numel]`");
    assert(is_int32_vector(inv_pos) &&
           "`MoeArgsortBincount` requires int32 `inv_pos` of shape `[numel]`");

    const auto same_device = [&](const Tensor tensor) {
      return tensor.device() == topk_ids.device();
    };
    assert(same_device(tokens_per_experts) && same_device(sorted_indices) &&
           same_device(inv_pos) &&
           "`MoeArgsortBincount` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MOE_ARGSORT_BINCOUNT_H_
