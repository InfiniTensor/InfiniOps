#include "native/cuda/nvidia/ops/qsa_sparse_paged_attention/kernel.cuh"

namespace infini::ops::qsa_sparse_paged_attention {

__global__ void merge(const float* partial, int splits, B* output) {
  merge_impl<B, kMaxSplits>(partial, splits, output);
}

}  // namespace infini::ops::qsa_sparse_paged_attention
