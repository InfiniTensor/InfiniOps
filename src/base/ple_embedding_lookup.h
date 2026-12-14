#ifndef INFINI_OPS_BASE_PLE_EMBEDDING_LOOKUP_H_
#define INFINI_OPS_BASE_PLE_EMBEDDING_LOOKUP_H_

#include <cassert>
#include <cstddef>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Gather PLE n-gram embedding rows from equally sized shards.
// shard_ptrs holds one device data pointer (as int64) per resident shard;
// the resident shards are the global shards
// [first_shard, first_shard + shard_ptrs.size(0)). Global row `r` lives in
// shard `r / rows_per_shard` at local row `r % rows_per_shard`.
//   out[token, head * head_dim + d] = shard[r / rows][r % rows, d]
// A row outside the resident range yields zeros, so a table sharded across
// ranks is completed by summing the partial vectors (all-reduce).
class PleEmbeddingLookup : public Operator<PleEmbeddingLookup> {
 public:
  PleEmbeddingLookup(const Tensor ids, const Tensor shard_ptrs,
                     int64_t rows_per_shard, int64_t first_shard, Tensor out) {
    assert(ids.ndim() == 2 && ids.dtype() == DataType::kInt64);
    assert(shard_ptrs.ndim() == 1 && shard_ptrs.numel() > 0 &&
           shard_ptrs.dtype() == DataType::kInt64);
    assert(rows_per_shard > 0 && first_shard >= 0);
    assert(out.ndim() == 2 && out.size(0) == ids.size(0) && ids.size(1) > 0 &&
           out.size(1) % ids.size(1) == 0);
    for (const auto& tensor : {ids, shard_ptrs, out}) {
      assert(tensor.device() == ids.device() && tensor.IsContiguous());
    }
  }

  virtual void operator()(const Tensor ids, const Tensor shard_ptrs,
                          int64_t rows_per_shard, int64_t first_shard,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
