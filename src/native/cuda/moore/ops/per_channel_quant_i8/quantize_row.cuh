#pragma once
#include "native/cuda/moore/caster.cuh"
namespace infini::ops::moore_per_channel_i8_detail {
__device__ inline float WarpMax(float value) {
  for (int offset = 16; offset; offset /= 2)
    value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
  return value;
}

// Keep a row in registers across the max reduction. Each lane
// loads one aligned vector, including the small QKV and output batches.
template <int Threads>
__device__ inline uint2 QuantizeVector(uint4 data, float& scale) {
  const int t = threadIdx.x;
  float values[8], maximum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    values[i] =
        __bfloat162float(reinterpret_cast<const __mt_bfloat16*>(&data)[i]);
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
  __shared__ float maxima[Threads / 32];
  maximum = WarpMax(maximum);
  if (t % 32 == 0) maxima[t / 32] = maximum;
  __syncthreads();
  if (t < 32) {
    maximum = WarpMax(t < Threads / 32 ? maxima[t] : 0.f);
    if (!t) maxima[0] = fmaxf(maximum, 1e-12f) / 127.f;
  }
  __syncthreads();
  scale = maxima[0];

  uint32_t bytes[2]{};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    int q = __float2int_rn(fminf(127.f, fmaxf(-127.f, values[i] / scale)));
    bytes[i / 4] |= uint32_t(uint8_t(q)) << ((i % 4) * 8);
  }
  return make_uint2(bytes[0], bytes[1]);
}

template <int Threads, int Routes = 0, int Vectors = Threads>
__global__ void QuantizeRow(const uint4* x, uint2* packed, float* scales,
                            const int* inverse = nullptr) {
  const int row = Routes == 1 ? blockIdx.x / 8 : blockIdx.x, t = threadIdx.x;
  static_assert(Vectors > 0 && Vectors <= Threads);
  // Pad the last warp with zeros for the row-wide maximum. All lanes must
  // participate in the reduction, including lanes without an output vector.
  const uint4 data = t < Vectors ? x[row * Vectors + t] : uint4{};
  float scale;
  const uint2 result = QuantizeVector<Threads>(data, scale);
  // During prefill each input is quantized once and sent to eight destinations.
  // For small batches issue one block per route to fill the machine.
#pragma unroll
  for (int j = 0; j < (Routes ? Routes : 1); ++j) {
    const int dst = Routes ? inverse[blockIdx.x * Routes + j] : row;
    if (dst >= 0) {
      if (!t) scales[dst] = scale;
      if (t < Vectors) packed[dst * Vectors + t] = result;
    }
  }
}
}  // namespace infini::ops::moore_per_channel_i8_detail
