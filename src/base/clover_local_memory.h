#pragma once

#include "operator.h"

namespace infini::ops {

// Block attention of a Clover preview: every token of a block attends to the
// valid tokens of the same block and to one bucket that reads the clean state
// of its slot. `q`, `k` and `v` are `[1, tokens, heads, 128]` in BF16 or FP16,
// with the value heads grouped onto the query and key heads; `state` is the
// FP32 `[slots, value_heads, 128, 128]` pool, `indices[r]` the slot of request
// r and `valid` the live rows. Query and key rows are L2-normalized. The
// history logit of a token is
// `history_bias + history_c * log(valid_tokens / block_size)` per value head,
// and its value is the state read scaled by `1 / sqrt(128)`, undecayed: the
// training formula applies no log decay to this bucket. The recurrent form of
// the same projections, `RecurrentGatedDeltaRule`, takes the decay. A row that
// is invalid, or that belongs to a request with an out-of-range slot, outputs
// zero. The state is only read.
class CloverLocalMemory : public Operator<CloverLocalMemory> {
 public:
  CloverLocalMemory(const Tensor q, const Tensor k, const Tensor v,
                    const Tensor state, const Tensor indices,
                    const Tensor valid, const Tensor logit_scale,
                    const Tensor history_bias, const Tensor history_c,
                    size_t block_size, Tensor out) {
    // The query and the key heads are grouped onto the value heads separately,
    // so `k` need not have as many heads as `q`; the kernels map a value head
    // onto `h / (value heads / query or key heads)`.
    assert((q.ndim() == 4 && q.size(0) == 1 && k.ndim() == 4 &&
            k.size(0) == 1 && k.size(1) == q.size(1) && k.size(3) == q.size(3) &&
            v.ndim() == 4 && v.size(0) == 1 && v.size(1) == q.size(1) &&
            q.size(2) > 0 && k.size(2) > 0 && v.size(2) > 0 &&
            v.size(2) % q.size(2) == 0 && v.size(2) % k.size(2) == 0 &&
            q.size(3) == 128 && v.size(3) == 128 && out.shape() == v.shape() &&
            state.ndim() == 4 && state.size(1) == v.size(2) &&
            state.size(2) == 128 && state.size(3) == 128 &&
            indices.ndim() == 1 && block_size > 0 && block_size <= 32 &&
            q.size(1) == indices.numel() * block_size &&
            valid.shape() == Tensor::Shape{q.size(1)}) &&
           "CloverLocalMemory: invalid sequence, head or state shape.");
    assert(
        (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16) &&
        k.dtype() == q.dtype() && v.dtype() == q.dtype() &&
        out.dtype() == q.dtype() && state.dtype() == DataType::kFloat32 &&
        "CloverLocalMemory: expected reduced data and an FP32 state.");
    assert((indices.dtype() == DataType::kInt32 ||
            indices.dtype() == DataType::kInt64) &&
           indices.IsContiguous() && valid.dtype() == DataType::kInt8 &&
           valid.IsContiguous() &&
           "CloverLocalMemory: invalid index/validity dtype.");
    for (const auto& scalar : {logit_scale, history_bias, history_c}) {
      assert(scalar.ndim() == 1 && scalar.numel() == v.size(2) &&
             scalar.IsContiguous() &&
             (scalar.dtype() == q.dtype() ||
              scalar.dtype() == DataType::kFloat32) &&
             "CloverLocalMemory: invalid per-head scalars.");
    }
    for (const auto& tensor : {k, v, state, indices, valid, logit_scale,
                               history_bias, history_c, out}) {
      assert(tensor.device() == q.device() &&
             "CloverLocalMemory: device mismatch.");
    }
    assert(!out.HasBroadcastDim() && "CloverLocalMemory: overlapping output.");
  }

  virtual void operator()(const Tensor q, const Tensor k, const Tensor v,
                          const Tensor state, const Tensor indices,
                          const Tensor valid, const Tensor logit_scale,
                          const Tensor history_bias, const Tensor history_c,
                          size_t block_size, Tensor out) const = 0;
};

}  // namespace infini::ops
