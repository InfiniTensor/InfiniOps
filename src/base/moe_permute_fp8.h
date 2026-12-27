#ifndef INFINI_OPS_BASE_MOE_PERMUTE_FP8_H_
#define INFINI_OPS_BASE_MOE_PERMUTE_FP8_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Gather already quantized E4M3 rows and scales; padding values are zero.
// Router IDs are unique within each token.
// Inverse columns follow ascending expert IDs so the final FP32 sum retains the
// reference accumulation order.
// Initialize inverse to -1 before invocation; unmapped routes keep this value.
class MoePermuteFp8 : public Operator<MoePermuteFp8> {
 public:
  MoePermuteFp8(const Tensor hidden, const Tensor scale, const Tensor ids,
                const Tensor weights, const Tensor sorted, const Tensor experts,
                const Tensor total, const int64_t block_size, Tensor packed,
                Tensor packed_scale, Tensor packed_weights, Tensor expert_rows,
                Tensor inverse) {
    assert(hidden.ndim() == 2 && ids.ndim() == 2 &&
           weights.shape() == ids.shape());
    assert(ids.size(0) == hidden.size(0) && ids.size(1) > 0);
    assert(block_size > 0 && sorted.ndim() == 1 &&
           sorted.numel() % block_size == 0);
    assert(experts.ndim() == 1 &&
           experts.numel() == sorted.numel() / block_size);
    assert(total.numel() == 1);
    assert((packed.shape() == Tensor::Shape{sorted.numel(), hidden.size(1)}));
    assert((packed_weights.shape() == Tensor::Shape{sorted.numel(), 1}));
    assert(expert_rows.shape() == sorted.shape() &&
           inverse.shape() == ids.shape());
    assert(hidden.dtype() == DataType::kUInt8 &&
           packed.dtype() == hidden.dtype());
    assert(hidden.size(1) % 128 == 0);
    assert(
        (scale.shape() == Tensor::Shape{hidden.size(0), hidden.size(1) / 128}));
    assert((packed_scale.shape() ==
            Tensor::Shape{sorted.numel(), hidden.size(1) / 128}));
    assert(scale.dtype() == DataType::kFloat32 &&
           packed_scale.dtype() == scale.dtype());
    assert(weights.dtype() == DataType::kFloat32 &&
           packed_weights.dtype() == weights.dtype());
    for (const auto tensor :
         {ids, sorted, experts, total, expert_rows, inverse})
      assert(tensor.dtype() == DataType::kInt32);
    for (const auto tensor :
         {hidden, scale, ids, weights, sorted, experts, total, packed,
          packed_scale, packed_weights, expert_rows, inverse})
      assert(tensor.device() == hidden.device() && tensor.IsContiguous());
  }
  virtual void operator()(const Tensor hidden, const Tensor scale,
                          const Tensor ids, const Tensor weights,
                          const Tensor sorted, const Tensor experts,
                          const Tensor total, const int64_t block_size,
                          Tensor packed, Tensor packed_scale,
                          Tensor packed_weights, Tensor expert_rows,
                          Tensor inverse) const = 0;
};
}  // namespace infini::ops
#endif
