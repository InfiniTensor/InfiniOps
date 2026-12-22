#ifndef INFINI_OPS_BASE_VOCAB_PARALLEL_ARGMAX_INFINILM_H_
#define INFINI_OPS_BASE_VOCAB_PARALLEL_ARGMAX_INFINILM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {

// Each rank writes one (score, local id) pair per row. A sum across ranks
// collects the disjoint pairs before the final argmax over contiguous shards.
// Each local index must be in [0, width).
class VocabParallelArgmaxInfinilm
    : public Operator<VocabParallelArgmaxInfinilm> {
 public:
  VocabParallelArgmaxInfinilm(const Tensor logits, const Tensor indices,
                              const int64_t rank, Tensor candidates) {
    assert(logits.ndim() == 2 &&
           (logits.dtype() == DataType::kFloat32 ||
            (logits.device().type() == Device::Type::kCambricon &&
             logits.dtype() == DataType::kBFloat16)));
    // Local indices must be exactly representable in FP32.
    assert(logits.size(1) && logits.size(1) <= (1u << 24));
    assert(indices.dtype() == DataType::kInt64 &&
           indices.numel() == logits.size(0));
    assert(candidates.ndim() == 3 && candidates.size(0) == logits.size(0) &&
           candidates.size(2) == 2 && candidates.dtype() == DataType::kFloat32);
    assert(rank >= 0 && static_cast<size_t>(rank) < candidates.size(1));
    assert(logits.device() == candidates.device() &&
           indices.device() == candidates.device());
    assert(logits.IsContiguous() && indices.IsContiguous() &&
           candidates.IsContiguous());
  }

  virtual void operator()(const Tensor logits, const Tensor indices,
                          const int64_t rank, Tensor candidates) const = 0;

  VocabParallelArgmaxInfinilm(const Tensor candidates, const int64_t width,
                              Tensor out) {
    assert(candidates.ndim() == 3 && candidates.size(1) &&
           candidates.size(2) == 2 && candidates.dtype() == DataType::kFloat32);
    assert(width > 0 && out.numel() == candidates.size(0) &&
           out.dtype() == DataType::kInt64);
    assert(out.device() == candidates.device());
    assert(candidates.IsContiguous() && out.IsContiguous());
  }

  virtual void operator()(const Tensor candidates, const int64_t width,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
