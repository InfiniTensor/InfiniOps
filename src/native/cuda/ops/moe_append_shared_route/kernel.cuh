#ifndef INFINI_OPS_CUDA_MOE_APPEND_SHARED_ROUTE_KERNEL_CUH_
#define INFINI_OPS_CUDA_MOE_APPEND_SHARED_ROUTE_KERNEL_CUH_

#include <cmath>
#include <cstdint>

namespace infini::ops {

// One 32-thread block per token; a lane owns one output column.
template <typename Weight>
__global__ void MoeAppendSharedRouteKernel(
    const float* __restrict__ topk_weights, const void* __restrict__ topk_ids,
    bool ids_i64, const Weight* __restrict__ shared_weight,
    float* __restrict__ out_weights, void* __restrict__ out_ids, int64_t topk,
    int64_t shared_expert) {
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  for (int64_t column = threadIdx.x; column <= topk; column += blockDim.x) {
    const int64_t out = token * (topk + 1) + column;
    if (column == topk) {
      float w = static_cast<float>(shared_weight[token]);
      int64_t eid = shared_expert;
      if (eid < 0) {
        eid = -eid - 1;
        w = 1.0f / (1.0f + expf(-w));
      }
      out_weights[out] = w;
      if (ids_i64)
        static_cast<int64_t*>(out_ids)[out] = eid;
      else
        static_cast<int32_t*>(out_ids)[out] = static_cast<int32_t>(eid);
      return;
    }
    const int64_t in = token * topk + column;
    out_weights[out] = topk_weights[in];
    if (ids_i64)
      static_cast<int64_t*>(out_ids)[out] =
          static_cast<const int64_t*>(topk_ids)[in];
    else
      static_cast<int32_t*>(out_ids)[out] =
          static_cast<const int32_t*>(topk_ids)[in];
  }
}
}  // namespace infini::ops
#endif
