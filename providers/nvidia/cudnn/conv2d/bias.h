#pragma once

#include <cuda_runtime_api.h>

namespace infini::ops::nvidia::cudnn {
void add_channel_bias(cudaStream_t stream, float *output, const float *bias,
                      unsigned count, unsigned channels, unsigned spatial);
} // namespace infini::ops::nvidia::cudnn
