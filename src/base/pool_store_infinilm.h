#ifndef INFINI_OPS_BASE_POOL_STORE_INFINILM_H_
#define INFINI_OPS_BASE_POOL_STORE_INFINILM_H_
#include "base/qk_norm_rope_index_infinilm.h"
#include "operator.h"
#define INFINI_OPS_MOORE_POOL_QUERY 1

namespace infini::ops {
// One or two decode tokens per sequence. Negative slots denote padding.
// Live slots are distinct, and the caller bounds positions by the cache.
class PoolStoreInfinilm : public Operator<PoolStoreInfinilm> {
 public:
  PoolStoreInfinilm(const Tensor projected, const Tensor ape,
                    const Tensor weight, const Tensor starts,
                    const Tensor slots, const Tensor table, float eps,
                    int64_t capacity, int64_t page_size, Tensor kv_state,
                    Tensor score_state, Tensor cache) {
    Validate(projected, ape, weight, starts, slots, table, capacity, page_size,
             kv_state, score_state, cache, 128);
  }
  PoolStoreInfinilm(const Tensor projected, const Tensor ape,
                    const Tensor weight, const Tensor starts,
                    const Tensor slots, const Tensor table, float eps,
                    int64_t capacity, int64_t page_size, Tensor kv_state,
                    Tensor score_state, Tensor cache, const Tensor index,
                    const Tensor index_ape, const Tensor index_weight,
                    int64_t index_capacity, Tensor index_kv, Tensor index_score,
                    Tensor keys, Tensor scales) {
    ValidatePair(projected, ape, weight, starts, slots, table, capacity,
                 page_size, kv_state, score_state, cache, index, index_ape,
                 index_weight, index_capacity, index_kv, index_score, keys,
                 scales);
  }
  // Query bundle: query, key, key norm, positions, index projection,
  // index logits and factors. Outputs: query, raw ring, index and scores.
  PoolStoreInfinilm(const Tensor projected, const Tensor ape,
                    const Tensor weight, const Tensor starts,
                    const Tensor slots, const Tensor table, float eps,
                    int64_t capacity, int64_t page_size, Tensor kv_state,
                    Tensor score_state, Tensor cache, const Tensor index,
                    const Tensor index_ape, const Tensor index_weight,
                    int64_t index_capacity, Tensor index_kv, Tensor index_score,
                    Tensor keys, Tensor scales,
                    const std::vector<Tensor> queries,
                    std::vector<Tensor> outputs) {
    ValidatePair(projected, ape, weight, starts, slots, table, capacity,
                 page_size, kv_state, score_state, cache, index, index_ape,
                 index_weight, index_capacity, index_kv, index_score, keys,
                 scales);
    if (queries.size() != 7 || outputs.size() != 4 || queries[0].ndim() != 3 ||
        queries[0].size(0) != projected.size(0))
      throw std::invalid_argument("Invalid combined query and pool batch");
    QkNormRopeIndexInfinilm::ValidateIndexed(
        queries[0], queries[1], queries[2], queries[3], table, starts, slots,
        queries[4], queries[5], queries[6], outputs[0], outputs[1], outputs[2],
        outputs[3]);
  }
  virtual void operator()(const Tensor projected, const Tensor ape,
                          const Tensor weight, const Tensor starts,
                          const Tensor slots, const Tensor table, float eps,
                          int64_t capacity, int64_t page_size, Tensor kv_state,
                          Tensor score_state, Tensor cache, const Tensor index,
                          const Tensor index_ape, const Tensor index_weight,
                          int64_t index_capacity, Tensor index_kv,
                          Tensor index_score, Tensor keys, Tensor scales,
                          const std::vector<Tensor> queries,
                          std::vector<Tensor> outputs) const = 0;
  virtual void operator()(const Tensor projected, const Tensor ape,
                          const Tensor weight, const Tensor starts,
                          const Tensor slots, const Tensor table, float eps,
                          int64_t capacity, int64_t page_size, Tensor kv_state,
                          Tensor score_state, Tensor cache) const = 0;
  virtual void operator()(const Tensor projected, const Tensor ape,
                          const Tensor weight, const Tensor starts,
                          const Tensor slots, const Tensor table, float eps,
                          int64_t capacity, int64_t page_size, Tensor kv_state,
                          Tensor score_state, Tensor cache, const Tensor index,
                          const Tensor index_ape, const Tensor index_weight,
                          int64_t index_capacity, Tensor index_kv,
                          Tensor index_score, Tensor keys,
                          Tensor scales) const = 0;

 private:
  static void ValidatePair(const Tensor projected, const Tensor ape,
                           const Tensor weight, const Tensor starts,
                           const Tensor slots, const Tensor table,
                           int64_t capacity, int64_t page_size, Tensor kv_state,
                           Tensor score_state, Tensor cache, const Tensor index,
                           const Tensor index_ape, const Tensor index_weight,
                           int64_t index_capacity, Tensor index_kv,
                           Tensor index_score, Tensor keys, Tensor scales) {
    Validate(projected, ape, weight, starts, slots, table, capacity, page_size,
             kv_state, score_state, cache, 4);
    const auto rows = kv_state.size(0);
    if (index_capacity <= 0 ||
        static_cast<size_t>(index_capacity) > table.size(0) / 4 ||
        index.shape() != Tensor::Shape{projected.size(0), 512} ||
        index_ape.shape() != Tensor::Shape{4, 256} ||
        index_weight.shape() != Tensor::Shape{128} ||
        keys.shape() !=
            Tensor::Shape{rows * static_cast<size_t>(index_capacity), 128} ||
        keys.device() != projected.device() ||
        keys.dtype() != DataType::kUInt8 || scales.numel() != keys.size(0))
      throw std::invalid_argument("Invalid DeepSeek index pool");
    CheckState(index_kv, index_score, rows, 8, 256, projected.device());
    for (const auto t : {index, index_ape, index_weight, scales})
      if (t.device() != projected.device() || t.dtype() != DataType::kFloat32)
        throw std::invalid_argument("Invalid index storage");
    if (index.stride(1) != 1 || index.stride(0) < 512 ||
        !index_ape.IsContiguous() || !index_weight.IsContiguous() ||
        !keys.IsContiguous() || !scales.IsContiguous())
      throw std::invalid_argument("Invalid index strides");
  }

  static void CheckState(Tensor kv, Tensor scores, size_t rows, size_t count,
                         size_t width, Device device) {
    for (const auto t : {kv, scores})
      if (t.device() != device || t.dtype() != DataType::kFloat32 ||
          t.shape() != Tensor::Shape{rows, count, width} || t.stride(2) != 1 ||
          t.stride(1) != static_cast<int64_t>(width) ||
          t.stride(0) < static_cast<int64_t>(count * width))
        throw std::invalid_argument("Invalid pool state");
  }
  static void Validate(const Tensor x, const Tensor ape, const Tensor weight,
                       const Tensor starts, const Tensor slots,
                       const Tensor table, int64_t capacity, int64_t page_size,
                       Tensor kv, Tensor scores, Tensor cache, size_t ratio) {
    size_t width = ratio == 4 ? 1024 : 512;
    if (starts.ndim() != 1 || !starts.numel() ||
        starts.shape() != slots.shape() || starts.dtype() != DataType::kInt32 ||
        slots.dtype() != DataType::kInt32 || x.ndim() != 2 ||
        x.size(1) != 2 * width || x.stride(1) != 1 ||
        x.stride(0) < static_cast<int64_t>(2 * width) ||
        x.dtype() != DataType::kFloat32 || !x.size(0) ||
        x.size(0) % starts.numel() || x.size(0) / starts.numel() > 2 ||
        table.ndim() != 2 || table.size(1) != 64 ||
        table.dtype() != DataType::kFloat32 ||
        weight.shape() != Tensor::Shape{512} ||
        weight.dtype() != DataType::kBFloat16 ||
        ape.shape() != Tensor::Shape{ratio, width} ||
        ape.dtype() != DataType::kFloat32 || kv.ndim() != 3 || !kv.size(0) ||
        page_size <= 0 || capacity <= 0 || capacity % page_size ||
        cache.ndim() != 2 || cache.dtype() != DataType::kUInt8 ||
        cache.stride(0) % 8 ||
        cache.size(0) !=
            kv.size(0) * static_cast<size_t>(capacity / page_size) ||
        static_cast<size_t>(page_size) > cache.size(1) / 584)
      throw std::invalid_argument("Invalid DeepSeek page pool");
    CheckState(kv, scores, kv.size(0), ratio == 4 ? 8 : 128, width, x.device());
    for (const auto t : {ape, weight, starts, slots, table, cache})
      if (t.device() != x.device() || !t.IsContiguous())
        throw std::invalid_argument("Invalid pool storage");
  }
};
}  // namespace infini::ops
#endif
