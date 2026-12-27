#ifndef INFINI_OPS_BASE_PAGED_SPARSE_ATTENTION_INFINILM_H_
#define INFINI_OPS_BASE_PAGED_SPARSE_ATTENTION_INFINILM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// MODEL1 q/out BF16[B,S,H,512], U8 cache[pages,stride], and physical I32
// indices[B,S,1,K]. Page layout follows MlaCacheStoreInfinilm. Indices carry
// causal masking. Lengths I32[B] bound each query's index list. Optional extra
// cache has its own page size. MlaMetadataInfinilm must describe these same
// index lengths. Sink F32[H] contributes only to the denominator. Out is
// disjoint from inputs.
class PagedSparseAttentionInfinilm
    : public Operator<PagedSparseAttentionInfinilm> {
 public:
  PagedSparseAttentionInfinilm(const Tensor q, const Tensor cache,
                               const Tensor indices, const Tensor lengths,
                               const Tensor sink,
                               const std::optional<Tensor> extra_cache,
                               const std::optional<Tensor> extra_indices,
                               const std::optional<Tensor> extra_lengths,
                               const Tensor metadata, const Tensor splits,
                               const int64_t page_size,
                               const int64_t extra_page_size,
                               const double scale, Tensor out) {
    assert(q.ndim() == 4 && q.size(0) > 0 && q.size(1) > 0);
    assert(q.size(2) > 0 && q.size(2) <= 64 && q.size(3) == 512);
    assert(q.dtype() == DataType::kBFloat16 && out.dtype() == q.dtype());
    assert(out.shape() == q.shape());
    assert(lengths.shape() == Tensor::Shape{q.size(0)});
    assert(lengths.dtype() == DataType::kInt32);
    assert(sink.shape() == Tensor::Shape{q.size(2)});
    assert(sink.dtype() == DataType::kFloat32);
    assert(metadata.ndim() == 2 && metadata.size(0) > 0 &&
           metadata.size(0) <= 64 && metadata.size(1) == 8);
    assert(splits.shape() == Tensor::Shape{q.size(0) + 1});
    assert(metadata.dtype() == DataType::kInt32 &&
           splits.dtype() == DataType::kInt32);
    const auto check_cache = [&](const Tensor kv, const Tensor selected,
                                 int64_t block_size) {
      assert(block_size > 0 && kv.ndim() == 2 && kv.size(0) > 0);
      assert(kv.dtype() == DataType::kUInt8);
      assert(kv.size(1) >= block_size * 584 && kv.stride(0) >= kv.size(1) &&
             kv.stride(0) % 8 == 0);
      assert(kv.stride(1) == 1 && kv.device() == q.device());
      assert(selected.ndim() == 4 && selected.size(0) == q.size(0) &&
             selected.size(1) == q.size(1) && selected.size(2) == 1);
      assert(selected.size(3) > 0 && selected.size(3) % 64 == 0);
      assert(selected.dtype() == DataType::kInt32);
      assert(selected.device() == q.device() && selected.IsContiguous());
    };
    check_cache(cache, indices, page_size);
    assert(extra_cache.has_value() == extra_indices.has_value());
    assert(extra_cache.has_value() == extra_lengths.has_value());
    if (extra_cache) {
      check_cache(*extra_cache, *extra_indices, extra_page_size);
      assert(extra_lengths->shape() == lengths.shape());
      assert(extra_lengths->dtype() == DataType::kInt32);
      assert(extra_lengths->device() == q.device() &&
             extra_lengths->IsContiguous());
    }
    for (const auto tensor : {q, lengths, sink, metadata, splits, out}) {
      assert(tensor.device() == q.device());
      assert(tensor.IsContiguous());
    }
  }
  virtual void operator()(const Tensor q, const Tensor cache,
                          const Tensor indices, const Tensor lengths,
                          const Tensor sink,
                          const std::optional<Tensor> extra_cache,
                          const std::optional<Tensor> extra_indices,
                          const std::optional<Tensor> extra_lengths,
                          const Tensor metadata, const Tensor splits,
                          const int64_t page_size,
                          const int64_t extra_page_size, const double scale,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
