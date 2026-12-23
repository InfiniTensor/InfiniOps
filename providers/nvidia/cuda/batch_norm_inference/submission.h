#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>

void batch_norm_launch(const float *input, const float *mean, const float *variance,
                       const float *scale, const float *bias, float *out,
                       std::size_t count, std::size_t channels, std::size_t spatial,
                       float epsilon, cudaStream_t stream);
