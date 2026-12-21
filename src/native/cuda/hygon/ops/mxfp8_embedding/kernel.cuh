#pragma once
#include <cuda_runtime.h>

#include <cub/block/block_reduce.cuh>

#include "native/cuda/hygon/caster.cuh"
namespace infini::ops::mxfp8_embedding {
static __global__ void Lookup(const int64_t* ids, const uint8_t* data,
                              const uint8_t* scales, int64_t first,
                              int64_t rows, int64_t width, int64_t total,
                              __nv_bfloat16* out) {
  using Cast = Caster<Device::Type::kHygon>;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += int64_t(gridDim.x) * blockDim.x) {
    const int64_t id = ids[i / width];
    float val = 0;
    if (id >= first && id - first < rows) {
      const int64_t offset = (id - first) * width + i % width;
      unsigned raw = data[offset], m = raw & 127, s = scales[offset / 32];
      float mag = m < 8 ? m * 0x1p-9f : __uint_as_float((m + (120 << 3)) << 20);
      val = (m == 127 || s == 255)
                ? __uint_as_float(0x7fc00000u)
                : ldexpf((raw & 128) ? -mag : mag, int(s) - 127);
    }
    out[i] = Cast::Cast<__nv_bfloat16>(val);
  }
}
}  // namespace infini::ops::mxfp8_embedding
