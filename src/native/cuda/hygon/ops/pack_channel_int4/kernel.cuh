#pragma once
#include "native/cuda/hygon/caster.cuh"

namespace infini::ops::hipc_pack {
// HIPC N32 order is [expert, K/64, N/32, 4, 32, 8 bytes].
// Each word holds 8 offset-binary nibbles in K order. Pair lanes i and
// i+4 as the high and low signed nibbles without materializing int8 weights.
template <int Block>
__global__ void Pack(const uint32_t* input, const __nv_bfloat16* scale,
                     int8_t* packed, float* channel_scale, int64_t words, int n,
                     int stride) {
  for (int64_t i = int64_t(blockIdx.x) * Block + threadIdx.x; i < words;
       i += int64_t(Block) * gridDim.x) {
    const int64_t row = i / stride;
    const int k = i % stride;
    const int r = row % n;
    const int within = ((r & 6) << 2) | ((r & 24) >> 2) | (r & 1);
    const int64_t tile = ((row / n) * (stride / 8) + k / 8) * (n / 32) + r / 32;
    const int64_t dst =
        (((tile * 4 + (k % 8) / 2) * 32 + within) * 2 + (k & 1)) * 4;
    const auto v = input[i] ^ 0x88888888u;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      packed[dst + j] = static_cast<int8_t>((((v >> (4 * j)) & 15) << 4) |
                                            ((v >> (16 + 4 * j)) & 15));
    if (!k)
      channel_scale[row] =
          Caster<Device::Type::kHygon>::Cast<float>(scale[row]) * (1.f / 16.f);
  }
}
}  // namespace infini::ops::hipc_pack
