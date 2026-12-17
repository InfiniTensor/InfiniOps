#ifndef INFINI_OPS_MOORE_MLA_CACHE_RESTORE_BATCH_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_MLA_CACHE_RESTORE_BATCH_INFINILM_KERNEL_CUH_

#include <musa_runtime.h>

namespace infini::ops {
namespace moore_mla_cache_restore_batch_infinilm_detail {
struct Cache {
  const uint8_t* saved;
  const int64_t* accepted;
  uint8_t* live;
  int64_t start, length;
  size_t stride;
};
struct Batch {
  Cache caches[64];
};

__global__ void Restore(Batch batch, int64_t window, int64_t page_size);

}  // namespace moore_mla_cache_restore_batch_infinilm_detail

}  // namespace infini::ops
#endif
