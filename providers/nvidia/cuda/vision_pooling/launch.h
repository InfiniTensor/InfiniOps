#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
void launch_pool(const float *, float *, std::int64_t *, int, int, int, int, int,
                 int, int, int, int, int, int, bool, cudaStream_t);
