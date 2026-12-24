#ifndef INFINI_OPS_BASE_QSA_PRE_INDEXER_H_
#define INFINI_OPS_BASE_QSA_PRE_INDEXER_H_

#include <climits>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

class QsaPreIndexer : public Operator<QsaPreIndexer> {
 public:
  QsaPreIndexer(const Tensor q, const Tensor k, const Tensor positions,
                const Tensor cos_sin_cache, const Tensor q_norm_weight,
                const Tensor k_norm_weight, const Tensor state_slots,
                const Tensor state_block_table, const Tensor query_start_loc,
                const Tensor logical_positions, const Tensor compressed_slots,
                const Tensor k_work_metadata, float eps, int64_t compress_ratio,
                std::optional<std::vector<int64_t>> mrope_section,
                std::optional<int64_t> rope_pos_offset, Tensor q_out,
                Tensor state_cache, Tensor compressed_cache) {
    if (q.ndim() != 2 || k.ndim() != 2 || q.size(1) != 512 ||
        k.size(1) != 128 || k.size(0) != q.size(0) || q_out.ndim() != 3 ||
        q_out.size(0) != q.size(0) || q_out.size(1) != 4 ||
        q_out.size(2) != 128 || q_norm_weight.numel() != 128 ||
        k_norm_weight.numel() != 128 || cos_sin_cache.ndim() != 2 ||
        !cos_sin_cache.numel() || cos_sin_cache.size(1) != 64 ||
        compress_ratio != 4 || !(eps > 0) ||
        (mrope_section && mrope_section->size() != 3) ||
        (rope_pos_offset && *rope_pos_offset != 128))
      throw std::invalid_argument(
          "qsa_pre_indexer: expected Qwen4 4x128 layout");
    for (const auto& t : {q, k, q_out, cos_sin_cache, q_norm_weight,
                          k_norm_weight, state_cache, compressed_cache})
      if (t.device() != q.device() || t.dtype() != DataType::kBFloat16 ||
          !t.IsContiguous())
        throw std::invalid_argument(
            "qsa_pre_indexer: expected contiguous BF16");
    for (const auto& t : {state_cache, compressed_cache})
      if (t.ndim() != 4 || t.size(2) != 1 || !t.numel())
        throw std::invalid_argument("qsa_pre_indexer: invalid cache");
    if (state_cache.size(1) < 4 ||
        state_cache.size(3) < (rope_pos_offset ? 140u : 128u) ||
        (rope_pos_offset && state_cache.size(3) % 4) ||
        compressed_cache.size(3) != 128 || query_start_loc.ndim() != 1 ||
        query_start_loc.numel() < 2 || state_block_table.ndim() != 2 ||
        state_block_table.size(0) < query_start_loc.numel() - 1 ||
        !state_block_table.size(1) || k_work_metadata.ndim() != 2 ||
        k_work_metadata.size(1) != 2 || q.size(0) > INT_MAX / 8 ||
        k_work_metadata.size(0) > INT_MAX / 2)
      throw std::invalid_argument("qsa_pre_indexer: incompatible metadata");
    for (const auto& t : {state_block_table, query_start_loc, k_work_metadata})
      if (t.device() != q.device() || !t.IsContiguous() ||
          t.dtype() != DataType::kInt32)
        throw std::invalid_argument("qsa_pre_indexer: expected int32 metadata");
    for (const auto& t :
         {state_slots, compressed_slots, logical_positions, positions})
      if (t.device() != q.device() || !t.IsContiguous() ||
          t.dtype() != DataType::kInt64 || !t.ndim() || t.size(-1) != q.size(0))
        throw std::invalid_argument(
            "qsa_pre_indexer: expected int64 positions and slots");
    if (state_slots.ndim() != 1 || compressed_slots.ndim() != 1 ||
        logical_positions.ndim() != 1 ||
        (positions.ndim() != 1 &&
         !(positions.ndim() == 2 && positions.size(0) == 3 && mrope_section)))
      throw std::invalid_argument(
          "qsa_pre_indexer: incompatible position shapes");
    if (mrope_section)
      for (auto v : *mrope_section)
        if (v < 0 || v > 32)
          throw std::invalid_argument(
              "qsa_pre_indexer: invalid rotary section");
  }

  virtual void operator()(
      const Tensor q, const Tensor k, const Tensor positions,
      const Tensor cos_sin_cache, const Tensor q_norm_weight,
      const Tensor k_norm_weight, const Tensor state_slots,
      const Tensor state_block_table, const Tensor query_start_loc,
      const Tensor logical_positions, const Tensor compressed_slots,
      const Tensor k_work_metadata, float eps, int64_t compress_ratio,
      std::optional<std::vector<int64_t>> mrope_section,
      std::optional<int64_t> rope_pos_offset, Tensor q_out, Tensor state_cache,
      Tensor compressed_cache) const = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_QSA_PRE_INDEXER_H_
