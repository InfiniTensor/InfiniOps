#include "kernel.h"
#include "native/cuda/moore/caster.cuh"

namespace infini::ops::moore_per_channel_i8_detail {
namespace {
__device__ float WarpMax(float value) {
  for (int offset = 16; offset; offset /= 2)
    value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
  return value;
}

template <typename T>
__global__ void Quantize(const T* input, int8_t* packed, float* scales,
                         size_t columns) {
  constexpr int kVector = 16 / sizeof(T);
  const size_t row = blockIdx.x;
  const size_t first = threadIdx.x * kVector;
  const size_t step = blockDim.x * kVector;
  __shared__ float maxima[8];
  float maximum = 0;
  for (size_t col = first; col < columns; col += step) {
    const uint4 packet =
        *reinterpret_cast<const uint4*>(input + row * columns + col);
    const auto* values = reinterpret_cast<const T*>(&packet);
#pragma unroll
    for (int i = 0; i < kVector; ++i)
      maximum = fmaxf(
          maximum, fabsf(Caster<Device::Type::kMoore>::Cast<float>(values[i])));
  }
  maximum = WarpMax(maximum);
  if (threadIdx.x % 32 == 0) maxima[threadIdx.x / 32] = maximum;
  __syncthreads();
  if (threadIdx.x < 32) {
    maximum = threadIdx.x < 8 ? maxima[threadIdx.x] : 0;
    maximum = WarpMax(maximum);
    if (!threadIdx.x) maxima[0] = fmaxf(maximum, 1e-12f) / 127.f;
  }
  __syncthreads();
  const float scale = maxima[0];
  if (!threadIdx.x) scales[row] = scale;
  for (size_t col = first; col < columns; col += step) {
    const uint4 packet =
        *reinterpret_cast<const uint4*>(input + row * columns + col);
    const auto* values = reinterpret_cast<const T*>(&packet);
    uint32_t bytes[2]{};
#pragma unroll
    for (int i = 0; i < kVector; ++i) {
      const float value = Caster<Device::Type::kMoore>::Cast<float>(values[i]);
      const int q = __float2int_rn(fminf(127.f, fmaxf(-127.f, value / scale)));
      bytes[i / 4] |= uint32_t(uint8_t(q)) << ((i % 4) * 8);
    }
    if constexpr (kVector == 8) {
      *reinterpret_cast<uint2*>(packed + row * columns + col) =
          make_uint2(bytes[0], bytes[1]);
    } else {
      *reinterpret_cast<uint32_t*>(packed + row * columns + col) = bytes[0];
    }
  }
}
}  // namespace

void Launch(const void* input, int8_t* packed, float* scale, DataType dtype,
            size_t rows, size_t columns, musaStream_t stream) {
  if (!rows) return;
  const size_t packed_alignment = dtype == DataType::kFloat32 ? 4 : 8;
  if (reinterpret_cast<uintptr_t>(input) % 16 ||
      reinterpret_cast<uintptr_t>(packed) % packed_alignment)
    throw std::invalid_argument(
        "Moore PerChannelQuantI8 requires aligned vectors");
  DispatchFunc<
      List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>>(
      dtype,
      [&](auto tag) {
        using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
        Quantize<<<rows, 256, 0, stream>>>(static_cast<const T*>(input), packed,
                                           scale, columns);
      },
      "Moore PerChannelQuantI8");
  if (musaGetLastError() != musaSuccess)
    throw std::runtime_error("Moore PerChannelQuantI8 launch failed");
}
}  // namespace infini::ops::moore_per_channel_i8_detail
