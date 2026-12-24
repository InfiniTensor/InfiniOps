#pragma once

#include <stdexcept>
#include <optional>
#include <vector>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/qwen4_exp/qsa.py
class QsaCompressNormMropeStore : public Operator<QsaCompressNormMropeStore> {
 public:
  QsaCompressNormMropeStore(const Tensor raw_keys, const Tensor raw_positions,
                  const Tensor compressor_state_cache,
                  const Tensor compressor_state_block_table, const Tensor token_to_req,
                  const Tensor query_start_loc, const Tensor logical_positions,
                  const Tensor compressed_slots, const int64_t compress_ratio,
                  const std::optional<Tensor> rope_cache,
                  const std::optional<Tensor> source_row_map,
                  const Tensor norm_weight, const Tensor rotary_cache,
                  Tensor compressed_cache, const double norm_eps) {
    const auto n = token_to_req.numel();
    const auto& state = compressor_state_cache;
    const auto& table = compressor_state_block_table;
    for (const auto& x : {raw_keys, state, norm_weight, rotary_cache, compressed_cache}) {
      if (x.device() != raw_keys.device() || x.dtype() != DataType::kBFloat16 ||
          x.ndim() == 0 || x.stride(-1) != 1)
        throw std::invalid_argument("QSA compression requires BF16 rows");
    }
    auto index = [&](const Tensor& x) {
      return x.device() == raw_keys.device() &&
             (x.dtype() == DataType::kInt32 || x.dtype() == DataType::kInt64);
    };
    for (const auto& x : {token_to_req, logical_positions, compressed_slots, query_start_loc}) {
      if (!index(x) || x.ndim() != 1 || !x.IsContiguous())
        throw std::invalid_argument("invalid QSA compression metadata");
    }
    if (compress_ratio != 4 || norm_eps <= 0 ||
        raw_keys.ndim() != 3 || raw_keys.size(1) != 1 || raw_keys.size(2) != 128 ||
        state.ndim() != 4 || !state.size(0) || state.size(1) < 4 ||
        state.size(2) != 1 || state.size(3) != 128 ||
        compressed_cache.ndim() != 4 || !compressed_cache.IsContiguous() ||
        compressed_cache.size(2) != 1 || compressed_cache.size(3) != 128 ||
        !index(table) || table.ndim() != 2 || !table.size(1) ||
        query_start_loc.numel() < 2 || table.size(0) < query_start_loc.numel() - 1 ||
        logical_positions.numel() != n || compressed_slots.numel() != n ||
        norm_weight.shape() != Tensor::Shape{128} ||
        rotary_cache.ndim() != 2 || !rotary_cache.size(0) || rotary_cache.size(1) != 64 ||
        !index(raw_positions) || raw_positions.shape() != Tensor::Shape{
             source_row_map && rope_cache ? raw_keys.size(0) : n, 1, 3} ||
        (source_row_map && (!index(*source_row_map) || !source_row_map->IsContiguous() ||
                            source_row_map->numel() < n)) ||
        (rope_cache && (!index(*rope_cache) || rope_cache->dtype() != DataType::kInt64 ||
                        rope_cache->shape() != Tensor::Shape{state.size(0), state.size(1), 1, 3})))
      throw std::invalid_argument("invalid QSA compression layout");
  }

  virtual void operator()(const Tensor raw_keys, const Tensor raw_positions,
                  const Tensor compressor_state_cache,
                  const Tensor compressor_state_block_table, const Tensor token_to_req,
                  const Tensor query_start_loc, const Tensor logical_positions,
                  const Tensor compressed_slots, const int64_t compress_ratio,
                  const std::optional<Tensor> rope_cache,
                  const std::optional<Tensor> source_row_map,
                  const Tensor norm_weight, const Tensor rotary_cache,
                  Tensor compressed_cache, const double norm_eps) const = 0;
};

}  // namespace infini::ops
