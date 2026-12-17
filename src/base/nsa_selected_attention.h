#ifndef INFINI_OPS_BASE_NSA_SELECTED_ATTENTION_H_
#define INFINI_OPS_BASE_NSA_SELECTED_ATTENTION_H_

#include <cassert>
#include <cstdint>
#include "operator.h"

namespace infini::ops {

// Fused selected-block attention for contiguous BF16 Q/K/V and int32 indices.
// Output is FP32 [B,M,H,D+1]: the last lane stores the per-head LSE.
class NsaSelectedAttention : public Operator<NsaSelectedAttention> {
 public:
  NsaSelectedAttention(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor indices, const int64_t block_size,
                       const double scale, Tensor out)
      : q_shape_{q.shape()}, k_shape_{k.shape()}, v_shape_{v.shape()},
        index_shape_{indices.shape()}, out_shape_{out.shape()},
        batch_{q.size(0)}, q_len_{q.size(1)}, heads_{q.size(2)},
        dim_{q.size(3)}, kv_len_{k.size(1)}, groups_{k.size(2)},
        slots_{indices.size(3)}, block_size_{ValidateBlockSize(block_size)},
        scale_{static_cast<float>(scale)} {
    assert(q.ndim() == 4 && k.ndim() == 4 && v.ndim() == 4 &&
           indices.ndim() == 4 && out.ndim() == 4);
    assert(q.dtype() == DataType::kBFloat16 &&
           k.dtype() == DataType::kBFloat16 &&
           v.dtype() == DataType::kBFloat16);
    assert(indices.dtype() == DataType::kInt32 && out.dtype() == DataType::kFloat32);
    assert(q.device() == k.device() && q.device() == v.device() &&
           q.device() == indices.device() && q.device() == out.device());
    assert(q.IsContiguous() && k.IsContiguous() && v.IsContiguous() &&
           indices.IsContiguous() && out.IsContiguous());
    assert(k.size(0) == batch_ && v.size(0) == batch_ &&
           k.size(1) == kv_len_ && v.size(1) == kv_len_ &&
           k.size(2) == groups_ && v.size(2) == groups_ &&
           k.size(3) == dim_ && v.size(3) == dim_);
    assert(heads_ % groups_ == 0 && q_len_ <= kv_len_ && dim_ == 128);
    assert(indices.size(0) == batch_ && indices.size(1) == q_len_ &&
           indices.size(2) == groups_);
    assert(out.size(0) == batch_ && out.size(1) == q_len_ &&
           out.size(2) == heads_ && out.size(3) == dim_ + 1);
  }

  virtual void operator()(const Tensor q, const Tensor k, const Tensor v,
                          const Tensor indices, const int64_t block_size,
                          const double scale, Tensor out) const = 0;

  template <typename TensorLike>
  static auto MakeReturnValue(const TensorLike& q, const TensorLike&,
                              const TensorLike&, const TensorLike&,
                              int64_t, double) {
    typename TensorLike::Shape shape{q.size(0), q.size(1), q.size(2),
                                     q.size(3) + 1};
    return TensorLike::Empty(shape, DataType::kFloat32, q.device());
  }

 protected:
  static Tensor::Size ValidateBlockSize(int64_t value) {
    assert(value > 0); return static_cast<Tensor::Size>(value);
  }
  Tensor::Shape q_shape_, k_shape_, v_shape_, index_shape_, out_shape_;
  Tensor::Size batch_, q_len_, heads_, dim_, kv_len_, groups_, slots_, block_size_;
  float scale_;
};
}  // namespace infini::ops
#endif
