#ifndef INFINI_OPS_BASE_QK_NORM_ROPE_INDEX_INFINILM_H_
#define INFINI_OPS_BASE_QK_NORM_ROPE_INDEX_INFINILM_H_
#include "operator.h"

namespace infini::ops {
// Paged decode with one 256-token raw ring per sequence. Nonnegative
// slots are unique within a batch. Negative slots represent padded rows.
class QkNormRopeIndexInfinilm : public Operator<QkNormRopeIndexInfinilm> {
 public:
  QkNormRopeIndexInfinilm(const Tensor query, const Tensor key,
                          const Tensor weight, const Tensor positions,
                          const Tensor cache, const Tensor starts,
                          const Tensor slots, const Tensor index,
                          const Tensor projection, const Tensor factors,
                          float eps, Tensor query_out, Tensor raw,
                          Tensor index_out, Tensor scores) {
    ValidateIndexed(query, key, weight, positions, cache, starts, slots, index,
                    projection, factors, query_out, raw, index_out, scores);
  }
  static void ValidateIndexed(const Tensor query, const Tensor key,
                              const Tensor weight, const Tensor positions,
                              const Tensor cache, const Tensor starts,
                              const Tensor slots, const Tensor index,
                              const Tensor projection, const Tensor factors,
                              Tensor query_out, Tensor raw, Tensor index_out,
                              Tensor scores) {
    if (query.ndim() != 3 || query.size(2) != 512 || query.size(1) == 0 ||
        query.dtype() != DataType::kBFloat16 ||
        query_out.shape() != query.shape() ||
        query_out.dtype() != query.dtype() ||
        key.shape() != Tensor::Shape{query.size(0), 512} ||
        key.dtype() != query.dtype() || key.stride(1) != 1 ||
        key.stride(0) < 512 || weight.shape() != Tensor::Shape{512} ||
        weight.dtype() != query.dtype() || positions.numel() != query.size(0) ||
        positions.dtype() != DataType::kInt64 || cache.ndim() != 2 ||
        cache.size(1) != 64 || cache.dtype() != DataType::kFloat32)
      throw std::invalid_argument("Invalid DeepSeek QK normalization layout");
    if (starts.ndim() != 1 || starts.size(0) == 0 ||
        slots.shape() != starts.shape() || starts.dtype() != DataType::kInt32 ||
        slots.dtype() != DataType::kInt32 || query.size(0) % starts.size(0) ||
        query.size(0) / starts.size(0) > 256 || raw.ndim() != 2 ||
        raw.dtype() != DataType::kUInt8 || raw.size(1) < 256 * 584 ||
        raw.stride(0) % 8)
      throw std::invalid_argument("Invalid DeepSeek raw page layout");
    for (const auto t :
         {query, weight, positions, cache, starts, slots, query_out, raw})
      if (t.device() != key.device() || !t.IsContiguous())
        throw std::invalid_argument("Invalid DeepSeek decode storage");
    const size_t tokens = query.size(0), rows = 2 * slots.size(0);
    if (!tokens || tokens > rows ||
        index.shape() != Tensor::Shape{tokens, 64, 128} ||
        index.dtype() != DataType::kBFloat16 ||
        projection.shape() != Tensor::Shape{tokens, 64} ||
        projection.dtype() != DataType::kFloat32 || projection.stride(1) != 1 ||
        projection.stride(0) < 64 || projection.device() != key.device() ||
        factors.numel() != 2 || factors.dtype() != DataType::kFloat32 ||
        index_out.shape() != Tensor::Shape{rows, 64, 128} ||
        index_out.dtype() != DataType::kUInt8 ||
        scores.shape() != Tensor::Shape{rows, 64} ||
        scores.dtype() != DataType::kFloat32)
      throw std::invalid_argument("Invalid DeepSeek indexed QK decode layout");
    for (const auto t : {index, factors, index_out, scores})
      if (t.device() != key.device() || !t.IsContiguous())
        throw std::invalid_argument("Invalid DeepSeek indexed QK storage");
  }
  virtual void operator()(const Tensor query, const Tensor key,
                          const Tensor weight, const Tensor positions,
                          const Tensor cache, const Tensor starts,
                          const Tensor slots, const Tensor index,
                          const Tensor projection, const Tensor factors,
                          float eps, Tensor query_out, Tensor raw,
                          Tensor index_out, Tensor scores) const = 0;
};
}  // namespace infini::ops
#endif
