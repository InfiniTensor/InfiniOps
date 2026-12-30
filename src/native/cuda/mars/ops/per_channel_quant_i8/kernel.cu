#include "kernel.h"
#include "native/cuda/mars/caster.cuh"
namespace infini::ops {
namespace {
using BF = __hpcc_bfloat16;
struct alignas(16) Input {
  BF v[8];
};
struct alignas(8) Output {
  int8_t v[8];
};
template <int Threads>
__global__ void DynamicQuant(const Input* src, Output* dst, float* scales,
                             size_t width) {
  __shared__ float partial[Threads / 32];
  const int t = threadIdx.x;
  src += size_t(blockIdx.x) * width;
  dst += size_t(blockIdx.x) * width;
  float peak = 0;
  for (size_t j = t; j < width; j += Threads) {
    auto a = src[j];
#pragma unroll
    for (int i = 0; i < 8; i++)
      peak = fmaxf(peak, fabsf(__bfloat162float(a.v[i])));
  }
#pragma unroll
  for (int j = 16; j > 0; j >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, j, 32));
  if (!(t & 31)) partial[t / 32] = peak;
  __syncthreads();
  peak = 1.e-12f;
#pragma unroll
  for (int i = 0; i < Threads / 32; i++) peak = fmaxf(peak, partial[i]);
  const float scale = __fdiv_rn(peak, 127.f);
  if (!t) scales[blockIdx.x] = scale;
  for (size_t j = t; j < width; j += Threads) {
    auto a = src[j];
    Output out;
#pragma unroll
    for (int i = 0; i < 8; i++)
      out.v[i] = static_cast<int8_t>(nearbyintf(fminf(
          127.f,
          fmaxf(-127.f, __fdiv_rn(__bfloat162float(a.v[i]) * 127.f, peak)))));
    dst[j] = out;
  }
}
}  // namespace
void Operator<PerChannelQuantI8, Device::Type::kMars>::operator()(
    const Tensor x, Tensor packed, Tensor scale) const {
  if (!x.numel()) return;
  if (reinterpret_cast<uintptr_t>(x.data()) % 16 ||
      reinterpret_cast<uintptr_t>(packed.data()) % 8)
    throw std::invalid_argument(
        "Mars PerChannelQuantI8 requires aligned vectors");
  DynamicQuant<256><<<x.size(0), 256, 0, static_cast<hcStream_t>(stream_)>>>(
      static_cast<const Input*>(x.data()), static_cast<Output*>(packed.data()),
      static_cast<float*>(scale.data()), x.size(1) / 8);
  if (hcGetLastError() != hcSuccess)
    throw std::runtime_error("Mars PerChannelQuantI8 launch failed");
}
}  // namespace infini::ops
