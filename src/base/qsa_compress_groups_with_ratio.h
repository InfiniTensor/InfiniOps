#ifndef INFINI_OPS_BASE_QSA_COMPRESS_GROUPS_WITH_RATIO_H_
#define INFINI_OPS_BASE_QSA_COMPRESS_GROUPS_WITH_RATIO_H_

#include <climits>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

class QsaCompressGroupsWithRatio : public Operator<QsaCompressGroupsWithRatio> {
 public:
  QsaCompressGroupsWithRatio(
      const Tensor raw_keys, const Tensor raw_positions,
      const Tensor compressor_state_cache,
      const Tensor compressor_state_block_table, const Tensor token_to_req,
      const Tensor query_start_loc, const Tensor logical_positions,
      const Tensor compressed_slots, std::optional<Tensor> rope_cache,
      int64_t compress_ratio, Tensor pooled, Tensor first_positions) {
    const auto n = token_to_req.numel();
    const auto& state = compressor_state_cache;
    const auto& table = compressor_state_block_table;
    if (n > INT_MAX || compress_ratio <= 0 || raw_keys.ndim() != 3 ||
        raw_keys.size(0) != n || raw_keys.size(1) != 1 ||
        raw_keys.size(2) != 128 || pooled.shape() != raw_keys.shape() ||
        raw_positions.ndim() != 3 || raw_positions.size(0) != n ||
        raw_positions.size(1) != 1 || raw_positions.size(2) != 3 ||
        first_positions.ndim() != 2 || first_positions.size(0) != n ||
        first_positions.size(1) != 3 || state.ndim() != 4 || !state.numel() ||
        state.size(1) < static_cast<size_t>(compress_ratio) ||
        state.size(2) != 1 || state.size(3) != 128 || table.ndim() != 2 ||
        !table.size(1) || query_start_loc.ndim() != 1 ||
        query_start_loc.numel() < 2 ||
        table.size(0) < query_start_loc.numel() - 1 ||
        token_to_req.ndim() != 1 ||
        logical_positions.shape() != token_to_req.shape() ||
        compressed_slots.shape() != token_to_req.shape())
      throw std::invalid_argument(
          "qsa_compress_groups_with_ratio: incompatible shapes");
    for (const auto& t : {raw_keys, pooled, state})
      if (t.device() != raw_keys.device() || t.dtype() != DataType::kBFloat16 ||
          t.stride(-1) != 1)
        throw std::invalid_argument(
            "QSA compression requires unit-stride BF16 vectors");
    for (const auto& t : {table, token_to_req, query_start_loc,
                          logical_positions, compressed_slots})
      if (t.device() != raw_keys.device() || !t.IsContiguous() ||
          (t.dtype() != DataType::kInt32 && t.dtype() != DataType::kInt64))
        throw std::invalid_argument(
            "QSA compression requires integer metadata");
    if (raw_positions.dtype() != DataType::kInt64 ||
        first_positions.dtype() != DataType::kInt64 ||
        raw_positions.device() != raw_keys.device() ||
        first_positions.device() != raw_keys.device() ||
        !first_positions.IsContiguous() || !pooled.IsContiguous() ||
        (rope_cache &&
         (rope_cache->device() != raw_keys.device() ||
          rope_cache->dtype() != DataType::kInt64 || rope_cache->ndim() != 4 ||
          rope_cache->size(0) != state.size(0) ||
          rope_cache->size(1) != state.size(1) || rope_cache->size(2) != 1 ||
          rope_cache->size(3) != 3)))
      throw std::invalid_argument(
          "QSA compression requires int64 position triples");
  }

  virtual void operator()(
      const Tensor raw_keys, const Tensor raw_positions,
      const Tensor compressor_state_cache,
      const Tensor compressor_state_block_table, const Tensor token_to_req,
      const Tensor query_start_loc, const Tensor logical_positions,
      const Tensor compressed_slots, std::optional<Tensor> rope_cache,
      int64_t compress_ratio, Tensor pooled, Tensor first_positions) const = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_QSA_COMPRESS_GROUPS_WITH_RATIO_H_
