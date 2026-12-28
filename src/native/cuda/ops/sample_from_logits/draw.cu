#if defined(WITH_TORCH) && (defined(WITH_HYGON) || defined(WITH_NVIDIA))

#include "kernel.cuh"

namespace infini::ops::cuda_sampling {
const char* draw_unfiltered(void* stream, const float* logits,
                            const float* params, int batch, int vocab,
                            float* sums, int64_t* ids, float* report) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  int tiles = 1 + (vocab - 1) / kDrawTile;
  tile_sums<<<tiles * batch, kThreads, 0, s>>>(logits, vocab, tiles, sums);
  select_token<<<batch, kThreads, 0, s>>>(logits, vocab, tiles, params, sums,
                                          ids, report);
  const auto status = cudaGetLastError();
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

const char* score_filtered(void* stream, const float* logits,
                           const float* sorted, const int64_t* order,
                           const int64_t* ids, const float* total,
                           const int64_t* count, int batch, int vocab,
                           int candidates, float* sums, float* report,
                           int32_t* top) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  int tiles = 1 + (vocab - 1) / kDrawTile;
  tile_sums<<<tiles * batch, kThreads, 0, s>>>(logits, vocab, tiles, sums);
  pack_scores<<<batch, kThreads, 0, s>>>(logits, sorted, order, ids, total,
                                         count, vocab, tiles, candidates, sums,
                                         report, top);
  const auto status = cudaGetLastError();
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
}  // namespace infini::ops::cuda_sampling
#endif
