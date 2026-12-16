#ifndef INFINI_OPS_MOORE_VOCAB_PARALLEL_ARGMAX_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_VOCAB_PARALLEL_ARGMAX_INFINILM_KERNEL_H_

#include "base/vocab_parallel_argmax_infinilm.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<VocabParallelArgmaxInfinilm, Device::Type::kMoore>
    : public VocabParallelArgmaxInfinilm {
 public:
  using VocabParallelArgmaxInfinilm::VocabParallelArgmaxInfinilm;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor logits, const Tensor indices, const int64_t rank,
                  Tensor candidates) const override {
    const auto count = candidates.size(0) * candidates.size(1);
    if (!count) return;
    moore_vocab_parallel_argmax_detail::Pack<<<
        (count + 127) / 128, 128, 0, static_cast<musaStream_t>(stream_)>>>(
        static_cast<const float*>(logits.data()),
        static_cast<const int64_t*>(indices.data()), logits.size(0),
        logits.size(1), candidates.size(1), rank,
        static_cast<float2*>(candidates.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }

  void operator()(const Tensor candidates, const int64_t width,
                  Tensor out) const override {
    if (!out.numel()) return;
    moore_vocab_parallel_argmax_detail::
        Select<<<(out.numel() + 127) / 128, 128, 0,
                 static_cast<musaStream_t>(stream_)>>>(
            static_cast<const float2*>(candidates.data()), out.numel(),
            candidates.size(1), width, static_cast<int64_t*>(out.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops

#endif
