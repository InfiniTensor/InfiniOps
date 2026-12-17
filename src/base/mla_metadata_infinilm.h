#ifndef INFINI_OPS_BASE_MLA_METADATA_INFINILM_H_
#define INFINI_OPS_BASE_MLA_METADATA_INFINILM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// Sparse FlashMLA schedule. Caller chooses 1..64 MP partitions and owns
// I32 metadata[parts,8], splits[batch+1]. Columns 0..4 are defined.
// Lengths are I32[batch]; each is in [0,topk]. Refresh when lengths change.
class MlaMetadataInfinilm : public Operator<MlaMetadataInfinilm> {
 public:
  MlaMetadataInfinilm(const Tensor lengths,
                      const std::optional<Tensor> extra_lengths,
                      const int64_t topk, const int64_t extra_topk,
                      Tensor metadata, Tensor splits) {
    assert(lengths.ndim() == 1 && lengths.size(0) > 0);
    assert(metadata.ndim() == 2 && metadata.size(0) > 0 &&
           metadata.size(0) <= 64 && metadata.size(1) == 8);
    assert(splits.shape() == Tensor::Shape{lengths.size(0) + 1});
    assert(topk > 0 && topk % 64 == 0);
    assert(extra_lengths.has_value() == (extra_topk > 0));
    assert(extra_topk >= 0 && extra_topk % 64 == 0);
    for (const auto tensor : {lengths, metadata, splits}) {
      assert(tensor.dtype() == DataType::kInt32);
      assert(tensor.device() == lengths.device() && tensor.IsContiguous());
    }
    if (extra_lengths) {
      assert(extra_lengths->shape() == lengths.shape());
      assert(extra_lengths->dtype() == DataType::kInt32);
      assert(extra_lengths->device() == lengths.device() &&
             extra_lengths->IsContiguous());
    }
  }
  virtual void operator()(const Tensor lengths,
                          const std::optional<Tensor> extra_lengths,
                          const int64_t topk, const int64_t extra_topk,
                          Tensor metadata, Tensor splits) const = 0;
};
}  // namespace infini::ops
#endif
