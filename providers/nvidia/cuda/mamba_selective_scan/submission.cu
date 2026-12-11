// CUDA recurrence from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d.
// Adapted from InfiniCore 1ab85ef1d3c2bce49edf1fc73a5b48becaf7552e:
// src/infiniop/ops/mamba_selective_scan/nvidia/mamba_selective_scan_nvidia.cu.
// Copyright 2025 InfiniTensor. MIT notice in LICENSES/InfiniCore-MIT.txt.
#include "submission.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::nvidia_mamba {
namespace {

// The fixed scan uses only float-to-storage and storage-to-float casts.
template <Device::Type>
struct Caster {
  template <class Dst, class Src>
  __device__ static __forceinline__ Dst Cast(Src x) {
    if constexpr (std::is_same_v<Dst, Src>)
      return x;
    else if constexpr (std::is_same_v<Src, half>)
      return __half2float(x);
    else if constexpr (std::is_same_v<Src, __nv_bfloat16>)
      return __bfloat162float(x);
    else if constexpr (std::is_same_v<Dst, half>)
      return __float2half(x);
    else
      return __float2bfloat16(x);
  }
};

template <bool Contiguous>
__device__ __forceinline__ std::size_t Offset(const MambaScanLayout& p, int i,
                                              std::size_t batch, std::size_t t,
                                              std::size_t ch) {
  if constexpr (Contiguous) {
    if (i == 5) return batch * p.states + t;
    if (i == 6 || i == 8) return batch;
    if (i == 9) return (batch * p.channels + t) * p.states + ch;
    return (batch * p.length + t) *
               ((i == 3 || i == 4) ? p.states : p.channels) +
           ch;
  }
  return batch * p.strides[i][0] + t * p.strides[i][1] + ch * p.strides[i][2];
}
template <Device::Type Dev, typename T, typename P, bool Contiguous>
__global__ void Scan(T* out, const T* x, const T* dt, const T* b, const T* c,
                     const P* a_log, const P* d, const T* gate, const T* bias,
                     float* state, MambaScanLayout p, std::size_t first) {
  const std::size_t linear =
      first + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= p.batch * p.channels) return;
  const auto ch = linear % p.channels, batch = linear / p.channels;
  for (std::size_t t = 0; t < p.length; ++t) {
    const float xt = Caster<Dev>::template Cast<float>(
        x[Offset<Contiguous>(p, 1, batch, t, ch)]);
    const float z = Caster<Dev>::template Cast<float>(
                        dt[Offset<Contiguous>(p, 2, batch, t, ch)]) +
                    Caster<Dev>::template Cast<float>(
                        bias[Offset<Contiguous>(p, 8, ch, 0, 0)]);
    const float dtv = z > 20.0f ? z : log1pf(expf(z));
    float y = 0.0f;
    for (std::size_t n = 0; n < p.states; ++n) {
      const float a = -expf(Caster<Dev>::template Cast<float>(
          a_log[Offset<Contiguous>(p, 5, ch, n, 0)]));
      const float discrete_a = expf(a * dtv);
      const float bn = Caster<Dev>::template Cast<float>(
          b[Offset<Contiguous>(p, 3, batch, t, n)]);
      const float cn = Caster<Dev>::template Cast<float>(
          c[Offset<Contiguous>(p, 4, batch, t, n)]);
      const auto si = Offset<Contiguous>(p, 9, batch, ch, n);
      const float s = discrete_a * state[si] + dtv * bn * xt;
      state[si] = s;
      y += s * cn;
    }
    y += xt * Caster<Dev>::template Cast<float>(
                  d[Offset<Contiguous>(p, 6, ch, 0, 0)]);
    const float g = Caster<Dev>::template Cast<float>(
        gate[Offset<Contiguous>(p, 7, batch, t, ch)]);
    y *= g / (1.0f + expf(-g));
    out[Offset<Contiguous>(p, 0, batch, t, ch)] =
        Caster<Dev>::template Cast<T>(y);
  }
}

template <class T, class P, bool Contiguous>
void launch(cudaStream_t stream, dim3 blocks, const MambaScanLayout &layout,
            const Buffers &p, std::size_t first) {
  Scan<Device::Type::kNvidia, T, P, Contiguous><<<blocks, 256, 0, stream>>>(
      static_cast<T *>(const_cast<void *>(p[0])), static_cast<const T *>(p[1]),
      static_cast<const T *>(p[2]), static_cast<const T *>(p[3]), static_cast<const T *>(p[4]),
      static_cast<const P *>(p[5]), static_cast<const P *>(p[6]), static_cast<const T *>(p[7]),
      static_cast<const T *>(p[8]), static_cast<float *>(const_cast<void *>(p[9])), layout, first);
}

template <class T, class P>
void scan(cudaStream_t stream, const MambaScanLayout &layout, const Buffers &buffers) {
  constexpr std::size_t cap = 65535u * 256u;
  const auto total = layout.batch * layout.channels;
  for (std::size_t first = 0; first < total;) {
    const auto count = std::min(cap, total - first);
    const dim3 blocks(static_cast<unsigned int>((count + 255) / 256));
    if (layout.contiguous)
      launch<T, P, true>(stream, blocks, layout, buffers, first);
    else
      launch<T, P, false>(stream, blocks, layout, buffers, first);
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("MambaSelectiveScan CUDA launch failed");
    first += count;
  }
}

template <class T>
void dispatch_parameters(cudaStream_t stream, DataType dtype, const MambaScanLayout &layout,
                         const Buffers &buffers) {
  if (dtype == DataType::kFloat32)
    scan<T, float>(stream, layout, buffers);
  else
    scan<T, T>(stream, layout, buffers);
}

} // namespace

void submit(cudaStream_t stream, DataType data_dtype, DataType parameter_dtype,
            const MambaScanLayout &layout, const Buffers &buffers) {
  if (!layout.batch || !layout.length || !layout.channels)
    return;
  switch (data_dtype) {
    case DataType::kFloat32:
      scan<float, float>(stream, layout, buffers);
      break;
    case DataType::kFloat16:
      dispatch_parameters<half>(stream, parameter_dtype, layout, buffers);
      break;
    case DataType::kBFloat16:
      dispatch_parameters<__nv_bfloat16>(stream, parameter_dtype, layout, buffers);
      break;
    default:
      throw std::invalid_argument("CudaMambaSelectiveScan");
  }
}

} // namespace infini::ops::nvidia_mamba
