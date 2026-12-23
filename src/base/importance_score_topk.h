#ifndef INFINI_OPS_BASE_IMPORTANCE_SCORE_TOPK_H_
#define INFINI_OPS_BASE_IMPORTANCE_SCORE_TOPK_H_
#include <cassert>
#include <cmath>
#include <cstdint>

#include "operator.h"
namespace infini::ops {
// Fused BF16 Importance Score + FLA-compatible Top-K. `packed_out` is a flat
// UInt8 buffer: optional FP32 scores followed by contiguous int32 indices.
class ImportanceScoreTopk : public Operator<ImportanceScoreTopk> {
 public:
  ImportanceScoreTopk(const Tensor q, const Tensor kcmp, const Tensor lse,
                      const int64_t block_size, const double scale,
                      const int64_t lse_layout, const int64_t requested_k,
                      const bool save_scores, Tensor packed_out)
      : batch_{q.size(0)},
        seq_len_{q.size(1)},
        heads_{q.size(2)},
        dim_{q.size(3)},
        groups_{kcmp.size(2)},
        candidate_len_{kcmp.size(1)},
        block_size_{ValidateBlockSize(block_size)},
        slots_{RoundedSlots(requested_k)},
        scale_{static_cast<float>(scale)},
        lse_layout_{ValidateLayout(lse_layout)},
        save_scores_{save_scores},
        row_count_{batch_ * seq_len_ * groups_},
        score_count_{row_count_ * candidate_len_},
        index_count_{row_count_ * slots_} {
    assert(q.ndim() == 4 && kcmp.ndim() == 4 && lse.ndim() == 3 &&
           packed_out.ndim() == 1);
    assert(q.dtype() == DataType::kBFloat16 &&
           kcmp.dtype() == DataType::kBFloat16);
    assert(lse.dtype() == DataType::kFloat32 &&
           packed_out.dtype() == DataType::kUInt8);
    assert(q.IsContiguous() && kcmp.IsContiguous() &&
           packed_out.IsContiguous());
    assert(q.device() == kcmp.device() && q.device() == lse.device() &&
           q.device() == packed_out.device());
    assert(groups_ > 0 && heads_ % groups_ == 0 && heads_ / groups_ > 0 &&
           heads_ / groups_ <= 16 && dim_ == 128);
    assert(candidate_len_ == (seq_len_ + block_size_ - 1) / block_size_);
    assert(candidate_len_ <= 128 && block_size_ == 64);
    if (lse_layout_ == 0)
      assert(lse.size(0) == batch_ && lse.size(1) == seq_len_ &&
             lse.size(2) == heads_);
    else
      assert(lse.size(0) == batch_ && lse.size(1) == heads_ &&
             lse.size(2) == seq_len_);
    const size_t expected_bytes =
        4 * (index_count_ + (save_scores_ ? score_count_ : 0));
    assert(packed_out.numel() == expected_bytes);
    assert(std::isfinite(scale_));
  }
  virtual void operator()(const Tensor q, const Tensor kcmp, const Tensor lse,
                          const int64_t block_size, const double scale,
                          const int64_t lse_layout, const int64_t requested_k,
                          const bool save_scores, Tensor packed_out) const = 0;
  template <typename TensorLike>
  static auto MakeReturnValue(const TensorLike& q, const TensorLike& kcmp,
                              const TensorLike&, int64_t, double, int64_t,
                              int64_t requested_k, bool save_scores) {
    const size_t b = q.size(0), m = q.size(1), g = kcmp.size(2),
                 l = kcmp.size(1);
    const size_t s = RoundedSlots(requested_k);
    const size_t bytes = 4 * (b * m * g * (s + (save_scores ? l : 0)));
    return TensorLike::Empty(typename TensorLike::Shape{bytes},
                             DataType::kUInt8, q.device());
  }

 protected:
  static Tensor::Size ValidateBlockSize(int64_t value) {
    assert(value == 64);
    return 64;
  }
  static Tensor::Size RoundedSlots(int64_t value) {
    assert(value > 0);
    Tensor::Size x = 1;
    while (x < static_cast<Tensor::Size>(value)) x <<= 1;
    assert(x <= 32);
    return x;
  }
  static Tensor::Size ValidateLayout(int64_t x) {
    assert(x == 0 || x == 1);
    return x;
  }
  Tensor::Size batch_, seq_len_, heads_, dim_, groups_, candidate_len_,
      block_size_, slots_;
  float scale_;
  Tensor::Size lse_layout_;
  bool save_scores_;
  Tensor::Size row_count_, score_count_, index_count_;
};
}  // namespace infini::ops
#endif
