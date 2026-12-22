#pragma once
#include "base/vocab_parallel_argmax_infinilm.h"
#include "native/cambricon/common.h"

namespace infini::ops {
void MluVocabPack(cnrtQueue_t, const void*, bool, const int64_t*, float*, int,
                  int, int, int);
void MluVocabSelect(cnrtQueue_t, const float*, int64_t*, int, int, int64_t);

template <>
class Operator<VocabParallelArgmaxInfinilm, Device::Type::kCambricon>
    : public VocabParallelArgmaxInfinilm {
 public:
  using VocabParallelArgmaxInfinilm::VocabParallelArgmaxInfinilm;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor logits, const Tensor indices, const int64_t rank,
                  Tensor pairs) const override {
    MluVocabPack(static_cast<cnrtQueue_t>(stream_), logits.data(),
                 logits.dtype() == DataType::kBFloat16,
                 static_cast<const int64_t*>(indices.data()),
                 static_cast<float*>(pairs.data()), logits.size(0),
                 logits.size(1), pairs.size(1), rank);
    CNRT_CHECK(cnrtGetLastError());
  }
  void operator()(const Tensor pairs, const int64_t width,
                  Tensor out) const override {
    MluVocabSelect(static_cast<cnrtQueue_t>(stream_),
                   static_cast<const float*>(pairs.data()),
                   static_cast<int64_t*>(out.data()), pairs.size(0),
                   pairs.size(1), width);
    CNRT_CHECK(cnrtGetLastError());
  }
};
}  // namespace infini::ops
