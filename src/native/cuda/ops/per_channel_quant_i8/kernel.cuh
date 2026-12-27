#pragma once

#include <cstddef>
#include <cstdint>

namespace infini::ops::per_channel_i8_detail {

// One 256-thread block per row. Keep the checkpoint's symmetric [-127, 127]
// range and round half-way values away from zero.
template <typename T>
__global__ void Kernel(const T* x, std::int8_t* packed, float* scale,
                       std::size_t rows, std::size_t width) {
  __shared__ float maximum[256];
  for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float peak = 0;
    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x)
      peak = fmaxf(peak, fabsf(float(x[row * width + c])));
    maximum[threadIdx.x] = peak;
    __syncthreads();
    for (unsigned step = 128; step; step /= 2) {
      if (threadIdx.x < step)
        maximum[threadIdx.x] =
            fmaxf(maximum[threadIdx.x], maximum[threadIdx.x + step]);
      __syncthreads();
    }
    const float s = fmaxf(maximum[0] / 127.f, 1e-8f);
    if (threadIdx.x == 0) scale[row] = s;
    const float inverse = 1.f / s;
    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x) {
      const float v = float(x[row * width + c]) * inverse;
      const int magnitude = int(floorf(fabsf(v) + 0.5f));
      const int q = v >= 0 ? magnitude : -magnitude;
      packed[row * width + c] =
          static_cast<std::int8_t>(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
    __syncthreads();
  }
}

}  // namespace infini::ops::per_channel_i8_detail
