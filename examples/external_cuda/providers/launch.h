#pragma once
#include <cstddef>
#include <cuda_runtime_api.h>
namespace external_rms {
int launch_threads();
void launch(const float *input, const float *weight, float *output,
            std::size_t batches, std::size_t heads, std::size_t width,
            std::size_t input_batch, std::size_t input_head,
            std::size_t output_batch, std::size_t output_head, float eps,
            cudaStream_t stream);
} // namespace external_rms
