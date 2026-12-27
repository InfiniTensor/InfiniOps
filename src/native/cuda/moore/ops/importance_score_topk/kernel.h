#ifndef INFINI_OPS_MOORE_IMPORTANCE_SCORE_TOPK_KERNEL_H_
#define INFINI_OPS_MOORE_IMPORTANCE_SCORE_TOPK_KERNEL_H_
#include "base/importance_score_topk.h"
#include "native/cuda/moore/ops/importance_score_topk/kernel.cuh"
#include "native/cuda/moore/runtime_.h"
namespace infini::ops {
template <>
class Operator<ImportanceScoreTopk, Device::Type::kMoore>
    : public ImportanceScoreTopk {
 public:
  using ImportanceScoreTopk::ImportanceScoreTopk;
  void operator()(const Tensor q, const Tensor kcmp, const Tensor lse,
                  const int64_t block_size, const double scale,
                  const int64_t lse_layout, const int64_t requested_k,
                  const bool save_scores, Tensor out) const override {
    using Backend = Runtime<Device::Type::kMoore>;
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const bool wmma_shape = dim_ == 128 && heads_ / groups_ >= 8 &&
                            heads_ / groups_ <= 16 && candidate_len_ <= 128;
    const size_t scalar_work = candidate_len_ * (heads_ / groups_);
    const unsigned threads =
        wmma_shape
            ? (candidate_len_ <= 4 ? 64 : (candidate_len_ <= 64 ? 128 : 256))
            : (dim_ == 128 && heads_ / groups_ == 2
                   ? (candidate_len_ <= 4 ? 64
                                          : (candidate_len_ <= 8 ? 128 : 256))
                   : (scalar_work <= 16 ? 128
                                        : (scalar_work <= 64 ? 256 : 512)));
    const size_t k_tile = candidate_len_ <= 16   ? 16
                          : candidate_len_ <= 32 ? 32
                          : candidate_len_ <= 64 ? 64
                                                 : 128;
    const unsigned shared_bytes =
        wmma_shape ? static_cast<unsigned>(128 * k_tile * sizeof(__mt_bfloat16))
                   : 0;
    constexpr unsigned rows_per_cta = 1;
    ImportanceScoreTopkKernel<Backend, rows_per_cta>
        <<<static_cast<unsigned>((row_count_ + rows_per_cta - 1) /
                                 rows_per_cta),
           threads, shared_bytes, stream>>>(
            reinterpret_cast<const __mt_bfloat16*>(q.data()),
            reinterpret_cast<const __mt_bfloat16*>(kcmp.data()),
            reinterpret_cast<const float*>(lse.data()),
            reinterpret_cast<uint8_t*>(out.data()), batch_, seq_len_, heads_,
            dim_, groups_, candidate_len_, slots_, block_size_, scale_,
            lse_layout_, save_scores_, q.strides()[0], q.strides()[1],
            q.strides()[2], q.strides()[3], kcmp.strides()[0],
            kcmp.strides()[1], kcmp.strides()[2], kcmp.strides()[3],
            lse.strides()[0], lse.strides()[1], lse.strides()[2]);
  }
};
}  // namespace infini::ops
#endif
