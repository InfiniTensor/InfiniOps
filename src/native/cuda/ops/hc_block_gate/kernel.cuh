#ifndef INFINI_OPS_CUDA_HC_BLOCK_GATE_KERNEL_CUH_
#define INFINI_OPS_CUDA_HC_BLOCK_GATE_KERNEL_CUH_

#include <cmath>
#include <cstddef>

namespace infini::ops {

template <typename T, int kBlockSize>
__global__ void HcBlockGateKernel(T* __restrict__ mixed_out,
                                  T* __restrict__ inject_out,
                                  const T* __restrict__ up,
                                  const T* __restrict__ normed,
                                  const T* __restrict__ inject_logits,
                                  const size_t rows, const size_t hidden_size,
                                  const size_t hc_count,
                                  const size_t inject_row_stride) {
  const size_t tid = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const size_t mixed_total = rows * hidden_size;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  if (tid < mixed_total) {
    const size_t row = tid / hidden_size;
    const size_t j = tid - row * hidden_size;
    const size_t base = row * hidden_size * hc_count + j;
    const T* up_row = up + base;
    const T* normed_row = normed + base;
    float acc = 0.0f;
    for (size_t g = 0; g < hc_count; ++g) {
      const float logit = static_cast<float>(up_row[g * hidden_size]);
      const T gate = static_cast<T>(1.0f / (1.0f + expf(-logit)));
      acc += static_cast<float>(gate) *
             static_cast<float>(normed_row[g * hidden_size]);
    }
    mixed_out[tid] = static_cast<T>(acc * inv_hc);
  }
  if (tid < rows * hc_count) {
    // inject_logits may be a column slice of a wider matrix.
    const size_t row = tid / hc_count;
    const size_t g = tid - row * hc_count;
    // inject_logits already carry the 1/hc scale (folded into the weights).
    const float logit =
        static_cast<float>(inject_logits[row * inject_row_stride + g]);
    inject_out[tid] = static_cast<T>(2.0f / (1.0f + expf(-logit)));
  }
}

}  // namespace infini::ops
#endif
