#ifndef INFINI_OPS_CUDA_NSA_SELECTED_ATTENTION_KERNEL_H_
#define INFINI_OPS_CUDA_NSA_SELECTED_ATTENTION_KERNEL_H_
#include <cassert>
#include "base/nsa_selected_attention.h"
#include "native/cuda/ops/nsa_selected_attention/kernel.cuh"

namespace infini::ops {
template <typename Backend>
class CudaNsaSelectedAttention : public NsaSelectedAttention {
 public:
  using NsaSelectedAttention::NsaSelectedAttention;
  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor indices, const int64_t block_size,
                  const double scale, Tensor out) const override {
    assert(block_size == static_cast<int64_t>(block_size_));
    constexpr unsigned threads = 128;
    const size_t grid = batch_ * q_len_ * heads_;
    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    NsaSelectedAttentionKernel<Backend>
        <<<static_cast<unsigned>(grid), threads, 0, stream>>>(
            reinterpret_cast<const __mt_bfloat16*>(q.data()),
            reinterpret_cast<const __mt_bfloat16*>(k.data()),
            reinterpret_cast<const __mt_bfloat16*>(v.data()),
            reinterpret_cast<const int32_t*>(indices.data()),
            reinterpret_cast<float*>(out.data()), batch_, q_len_, heads_, dim_,
            kv_len_, groups_, slots_, block_size_, scale_);
  }
};
}  // namespace infini::ops
#endif
