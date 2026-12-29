#include <cub/block/block_scan.cuh>

#include "native/cuda/nvidia/ops/qsa_select_paged_tokens/kernel.cuh"

namespace infini::ops::qsa_index {

using Scan = cub::BlockScan<int, 256>;

__global__ void prepare(const B* proj, const B* weight, const int64_t* pos,
                        int pitch, const int64_t* slots, B* cache, int n,
                        float eps, float theta) {
  prepare_impl<B>(proj, weight, pos, pitch, slots, cache, n, eps, theta);
}

__global__ void score_keys(const B* proj, const B* weight, const int64_t* pos,
                           int pitch, Pages pages, const B* cache,
                           float* scores, int width, float eps, float theta) {
  score_keys_impl<B>(proj, weight, pos, pitch, pages, cache, scores, width, eps,
                     theta);
}

__global__ void choose(Pages pages, const float* scores, int width, int* ids) {
  choose_impl<Scan>(pages, scores, width, ids);
}

__global__ void select_logical(const B* q, const B* cache, const int* table,
                               const int* req, const int* positions,
                               const int* lengths, int batch, int stride,
                               int pages, int page, int width, int warps,
                               int* out) {
  select_logical_impl<B, Scan>(q, cache, table, req, positions, lengths, batch,
                               stride, pages, page, width, warps, out);
}

}  // namespace infini::ops::qsa_index
