// State updates reuse KvCompressInfinilm, adapted from InfiniCore
// f16d6bb0fcc244cc4b393004551c318f62331d79. MIT: LICENSES/InfiniCore-MIT.txt.
#ifndef INFINI_OPS_MOORE_KV_COMPRESS_INFINILM_COMMIT_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_KV_COMPRESS_INFINILM_COMMIT_INFINILM_KERNEL_CUH_

#include <musa_runtime.h>

namespace infini::ops {
namespace moore_kv_compress_commit_infinilm_detail {
struct State {
  const float *saved_kv, *saved_scores, *kv, *scores, *ape;
  const int64_t* accepted;
  float *kv_state, *score_state;
  int64_t start;
  size_t kv_stride, score_stride, width, ratio;
};
struct Batch {
  State states[32];
};

__global__ void Commit(Batch batch);

}  // namespace moore_kv_compress_commit_infinilm_detail

}  // namespace infini::ops
#endif
