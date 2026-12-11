#pragma once
#include <mcr/mc_runtime.h>
#include <cmath>
#include <cstdint>
#include <climits>

template<class T>
__global__ void argmax_kernel(const T *input, int64_t *output, int64_t rows, int64_t width, T *max_values = nullptr) {
  __shared__ float values[256];
  __shared__ int64_t indices[256];
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    int tid = threadIdx.x;
    float best = -INFINITY;
    int64_t position = INT64_MAX;
    for (int64_t col = tid; col < width; col += blockDim.x) {
      float value = float(input[row * width + col]);
      if ((isnan(value) && (!isnan(best) || col < position)) ||
          (!isnan(best) && (value > best || (value == best && col < position)))) {
        best = value;
        position = col;
      }
    }
    values[tid] = best;
    indices[tid] = position;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
      if (tid < stride) {
        float value = values[tid + stride];
        int64_t index = indices[tid + stride];
        if ((isnan(value) && (!isnan(values[tid]) || index < indices[tid])) ||
            (!isnan(values[tid]) && (value > values[tid] ||
              (value == values[tid] && index < indices[tid])))) {
          values[tid] = value;
          indices[tid] = index;
        }
      }
      __syncthreads();
    }
    if (!tid) { output[row] = indices[0]; if (max_values) max_values[row] = input[row * width + indices[0]]; }
    __syncthreads();
  }
}


