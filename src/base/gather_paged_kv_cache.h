#ifndef INFINI_OPS_BASE_GATHER_PAGED_KV_CACHE_H_
#define INFINI_OPS_BASE_GATHER_PAGED_KV_CACHE_H_
#include "operator.h"
namespace infini::ops {
// Read a rectangular logical token range from paged key/value latents.
// With end_positions [batch] (int64, inclusive), read up to out.size(1)
// tokens ending at each position and zero-fill the suffix for short requests.
// Otherwise start is the first logical position shared by the batch.
class GatherPagedKvCache : public Operator<GatherPagedKvCache> {
 public:
  GatherPagedKvCache(const Tensor cache, const Tensor block_table,
                     int64_t start, Tensor out,
                     const std::optional<Tensor> end_positions = std::nullopt) {
  }
  virtual void operator()(
      const Tensor cache, const Tensor block_table, int64_t start, Tensor out,
      const std::optional<Tensor> end_positions = std::nullopt) const = 0;
};
}  // namespace infini::ops
#endif
