#ifndef INFINI_OPS_BASE_PLE_EMBEDDING_LOOKUP_H_
#define INFINI_OPS_BASE_PLE_EMBEDDING_LOOKUP_H_

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Gather PLE n-gram embedding rows from equally sized shards.
// The resident tensors cover [first_shard, first_shard + shards.size()).
// Global row `r` lives in shard `r / rows_per_shard` at local row `r %
// rows_per_shard`.
//   out[token, head * head_dim + d] = shard[r / rows][r % rows, d]
// A row outside the resident range yields zeros, so a table sharded across
// ranks is completed by summing the partial vectors (all-reduce).
// Graph replay retains pointers, including all backing embedding tables.
// Keep them alive until the last replay completes. Update IDs in stream
// order and recapture after changing storage addresses or layout.
class PleEmbeddingLookup : public Operator<PleEmbeddingLookup> {
 public:
  PleEmbeddingLookup(const Tensor ids, const std::vector<Tensor> shards,
                     int64_t rows_per_shard, int64_t first_shard, Tensor out) {
    if (ids.ndim() != 2 || ids.dtype() != DataType::kInt64 ||
        !ids.IsContiguous() || ids.size(1) == 0 || shards.empty() ||
        first_shard < 0 || rows_per_shard <= 0 || out.ndim() != 2 ||
        out.size(0) != ids.size(0) || out.size(1) == 0 ||
        out.size(1) % ids.size(1) != 0 || out.device() != ids.device() ||
        !out.IsContiguous()) {
      throw std::invalid_argument(
          "Invalid PleEmbeddingLookup input or output layout");
    }
    const auto width = out.size(1) / ids.size(1);
    for (const auto& shard : shards) {
      if (shard.ndim() != 2 ||
          shard.size(0) != static_cast<size_t>(rows_per_shard) ||
          shard.size(1) != width || shard.dtype() != out.dtype() ||
          shard.device() != ids.device() || !shard.IsContiguous()) {
        throw std::invalid_argument(
            "PleEmbeddingLookup requires contiguous local shards "
            "[rows_per_shard, head_dim] matching out dtype and device");
      }
    }
  }

  virtual void operator()(const Tensor ids, const std::vector<Tensor> shards,
                          int64_t rows_per_shard, int64_t first_shard,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
