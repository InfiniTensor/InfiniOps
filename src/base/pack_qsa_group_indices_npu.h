#pragma once

#include <stdexcept>
#include <optional>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/qwen4_exp/qsa.py
class PackQsaGroupIndicesNpu : public Operator<PackQsaGroupIndicesNpu> {
 public:
  PackQsaGroupIndicesNpu(const Tensor block_indices, const Tensor query_positions,
                  const Tensor sequence_lengths, const Tensor token_to_req,
                  const int64_t compress_ratio, const int64_t token_topk, Tensor out,
                  const std::optional<Tensor> key, const std::optional<Tensor> value,
                  std::optional<Tensor> key_cache, std::optional<Tensor> value_cache,
                  const std::optional<Tensor> slot_mapping,
                  const std::optional<Tensor> source_row_map) {
    auto index = [&](const Tensor& x) {
      return x.device() == out.device() && x.IsContiguous() && x.ndim() == 1 &&
             (x.dtype() == DataType::kInt64 || x.dtype() == DataType::kInt32);
    };
    if (!index(query_positions) || !index(sequence_lengths) || !index(token_to_req) ||
        query_positions.numel() != token_to_req.numel() ||
        block_indices.device() != out.device() || block_indices.ndim() != 2 ||
        block_indices.dtype() != DataType::kInt32 || out.dtype() != DataType::kInt32 ||
        !out.IsContiguous() || compress_ratio <= 0 || token_topk <= 0 ||
        token_topk > INT32_MAX || token_topk % compress_ratio ||
        block_indices.size(0) != query_positions.numel() ||
        block_indices.size(1) != static_cast<size_t>(token_topk / compress_ratio) ||
        out.shape() != Tensor::Shape{block_indices.size(0),
             block_indices.size(1) + static_cast<size_t>(compress_ratio - 1)})
      throw std::invalid_argument("invalid QSA packed index shape");
    if (key || value || key_cache || value_cache || slot_mapping || source_row_map) {
      if (!key || !value || !key_cache || !value_cache || !slot_mapping ||
          !index(*slot_mapping) || (source_row_map && (!index(*source_row_map) ||
          source_row_map->numel() < slot_mapping->numel())) ||
          key_cache->ndim() != 4 || key_cache->size(2) != 1 ||
          key_cache->shape() != value_cache->shape() ||
          !key_cache->IsContiguous() || !value_cache->IsContiguous() ||
          !(key->ndim() == 2 || (key->ndim() == 3 && key->size(1) == 1)) ||
          key->shape() != value->shape() || key->size(-1) != key_cache->size(3) ||
          key->stride(-1) != 1 || value->stride(-1) != 1)
        throw std::invalid_argument("invalid QSA packed KV layout");
      for (const auto& t : {*key, *value, *key_cache, *value_cache}) {
        if (t.device() != out.device() || t.dtype() != DataType::kBFloat16)
          throw std::invalid_argument("QSA packed KV requires BF16");
      }
    }
  }

  virtual void operator()(const Tensor block_indices, const Tensor query_positions,
                  const Tensor sequence_lengths, const Tensor token_to_req,
                  const int64_t compress_ratio, const int64_t token_topk, Tensor out,
                  const std::optional<Tensor> key, const std::optional<Tensor> value,
                  std::optional<Tensor> key_cache, std::optional<Tensor> value_cache,
                  const std::optional<Tensor> slot_mapping,
                  const std::optional<Tensor> source_row_map) const = 0;
};

}  // namespace infini::ops
