#pragma once

#include "native/cuda/moore/caster.cuh"

namespace infini::ops::moore_i8_grouped_detail {

// Pass row boundaries as kernel arguments without a separate device upload.
struct GroupEnds {
  int32_t rows[256];
};

template <typename T>
__global__ void Dequantize(const int32_t* accumulator, const float* a_scale,
                           const float* b_scale, T* out, size_t width,
                           size_t first_row, size_t first_group, int groups,
                           GroupEnds ends) {
  const size_t row = first_row + blockIdx.x;
  int lo = 0, hi = groups;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (row < ends.rows[mid])
      hi = mid;
    else
      lo = mid + 1;
  }
  const float scale = a_scale[row];
  b_scale += (first_group + lo) * width;
  for (size_t col = (blockIdx.y * blockDim.x + threadIdx.x) * 4; col < width;
       col += size_t(gridDim.y) * blockDim.x * 4) {
    const size_t pos = row * width + col;
    const int4 acc = *reinterpret_cast<const int4*>(accumulator + pos);
    const float4 ws = *reinterpret_cast<const float4*>(b_scale + col);
    alignas(16) T result[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float value = (reinterpret_cast<const int32_t*>(&acc)[i] * scale) *
                          reinterpret_cast<const float*>(&ws)[i];
      result[i] = Caster<Device::Type::kMoore>::Cast<T>(value);
    }
    if constexpr (sizeof(T) == 2)
      *reinterpret_cast<uint2*>(out + pos) = *reinterpret_cast<uint2*>(result);
    else
      *reinterpret_cast<float4*>(out + pos) =
          *reinterpret_cast<float4*>(result);
  }
}

}  // namespace infini::ops::moore_i8_grouped_detail
