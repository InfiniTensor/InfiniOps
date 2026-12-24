#pragma once

#include <cstddef>

namespace infini::ops::cuda_style {

// The caller has validated extents, strides, output disjointness and address
// spans. Use one block per contiguous reduction row, or tile adjacent output
// elements so the strided reduction still reads consecutive input elements.
template <class T, class Layout, class Conversion,
          unsigned OutputLanes, unsigned ReduceLanes>
__global__ void parallel_sum_kernel(const T *__restrict__ input,
                                    T *__restrict__ out, Layout layout,
                                    std::size_t output_count) {
  static_assert(OutputLanes * ReduceLanes == 256);
  static_assert((ReduceLanes & (ReduceLanes - 1)) == 0);
  const unsigned output_lane = OutputLanes == 1 ? 0 : threadIdx.x;
  const unsigned reduce_lane = OutputLanes == 1 ? threadIdx.x : threadIdx.y;
  const auto pos = std::size_t(blockIdx.x) * OutputLanes + output_lane;
  const auto slot = reduce_lane * OutputLanes + output_lane;
  __shared__ float partial[OutputLanes * ReduceLanes];

  float value = 0.0f;
  if (pos < output_count) {
    auto remaining = pos;
    std::size_t source = 0;
    for (int d = layout.rank - 1; d >= 0; --d) {
      if (d == layout.axis) continue;
      source += (remaining % std::size_t(layout.shape[d])) *
                std::size_t(layout.stride[d]);
      remaining /= std::size_t(layout.shape[d]);
    }
    const auto length = std::size_t(layout.reduce_length);
    const auto stride = std::size_t(layout.stride[layout.axis]);
    for (std::size_t r = reduce_lane; r < length; r += ReduceLanes)
      value += Conversion::load(input[source + r * stride]);
  }
  partial[slot] = value;
  __syncthreads();
  for (unsigned step = ReduceLanes / 2; step; step /= 2) {
    if (reduce_lane < step)
      partial[slot] += partial[slot + step * OutputLanes];
    __syncthreads();
  }
  if (reduce_lane == 0 && pos < output_count)
    out[pos] = Conversion::store(partial[slot]);
}

} // namespace infini::ops::cuda_style
