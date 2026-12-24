#pragma once

#include <stdexcept>
#include <optional>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/qwen4_exp/qsa.py
class QsaStoreKeyPositionRows : public Operator<QsaStoreKeyPositionRows> {
 public:
  QsaStoreKeyPositionRows(Tensor key_cache, Tensor position_cache,
                  const Tensor slot_mapping, const Tensor key_rows,
                  const Tensor position_rows, const std::optional<Tensor> source_row_map) {
    const auto is_index = [](const Tensor& t) {
      return t.dtype() == DataType::kInt32 || t.dtype() == DataType::kInt64;
    };
    const auto rows_ok = [](const Tensor& x, size_t width) {
      return (x.ndim() == 2 || (x.ndim() == 3 && x.size(1) == 1)) &&
             x.size(x.ndim() - 1) == width;
    };
    if (key_cache.ndim() != 4 || position_cache.ndim() != 4 ||
        key_cache.size(2) != 1 || position_cache.size(2) != 1 ||
        !key_cache.IsContiguous() || !position_cache.IsContiguous() ||
        position_cache.size(3) != 3 || key_cache.size(0) != position_cache.size(0) ||
        key_cache.size(1) != position_cache.size(1) ||
        !rows_ok(key_rows, key_cache.size(3)) || !rows_ok(position_rows, 3) ||
        key_rows.size(0) != position_rows.size(0) ||
        key_cache.dtype() != DataType::kBFloat16 || key_rows.dtype() != key_cache.dtype() ||
        !is_index(position_cache) || !is_index(position_rows) ||
        !is_index(slot_mapping) || slot_mapping.ndim() != 1 ||
        (source_row_map && (!is_index(*source_row_map) || source_row_map->ndim() != 1 ||
                            source_row_map->numel() < slot_mapping.numel() ||
                            source_row_map->device() != key_cache.device())))
      throw std::invalid_argument("invalid QSA key/position cache layout");
    for (const auto& t : {position_cache, slot_mapping, key_rows, position_rows}) {
      if (t.device() != key_cache.device())
        throw std::invalid_argument("QSA cache device mismatch");
    }
  }

  virtual void operator()(Tensor key_cache, Tensor position_cache,
                  const Tensor slot_mapping, const Tensor key_rows,
                  const Tensor position_rows, const std::optional<Tensor> source_row_map) const = 0;
};

}  // namespace infini::ops
