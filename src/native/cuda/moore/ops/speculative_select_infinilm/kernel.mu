#include "kernel.cuh"

namespace infini::ops::moore_speculative_select_detail {

__global__ void Select(const int64_t* accepted, const int64_t* sampled,
                       const uint16_t* hidden, size_t length, size_t width,
                       int64_t* next, int64_t* seed, uint16_t* out) {
  const size_t row = blockIdx.x;
  const auto count = accepted[row * (length + 3)];
  const auto index = count ? count - 1 : 0;
  if (!threadIdx.x) {
    next[row] = accepted[row * (length + 3) + count + 2];
    seed[row] = sampled[row * length + index];
  }
  for (size_t d = threadIdx.x; d < width; d += blockDim.x)
    out[row * width + d] = hidden[(row * length + index) * width + d];
}

}  // namespace infini::ops::moore_speculative_select_detail
