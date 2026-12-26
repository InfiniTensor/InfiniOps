#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>

namespace infini::ops::hygon {
namespace packed_silu {

struct alignas(8) Pack {
  __nv_bfloat16 values[4];
};

// A block stays in one row, so no per-element quotient or view traversal
// is needed. Both halves and the destination start at pack boundaries.
template<bool Staged>
__global__ void rows(const Pack *input, Pack *out, unsigned width,
                     unsigned input_pitch, unsigned out_pitch) {
  const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const auto *gate = input + blockIdx.y * input_pitch + col;
  const Pack x = *gate;
  const Pack up = gate[width];
  Pack result;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const float g = __bfloat162float(x.values[i]);
    float a;
    if constexpr (Staged) {
      a = __bfloat162float(__float2bfloat16_rn(g / (1.f + expf(-g))));
    } else {
      a = g / (1.f + exp(-g));
    }
    result.values[i] = __float2bfloat16_rn(a * __bfloat162float(up.values[i]));
  }
  out[blockIdx.y * out_pitch + col] = result;
}

template<bool Staged>
bool launch(const Tensor &input, const Tensor &out, cudaStream_t stream) {
  if (out.dtype() != DataType::kBFloat16 || !out.numel()) return false;
  const auto width = out.size(-1);
  const auto count = out.numel() / width;
  if (width < 512 || width % 4 || count > 65535 ||
      (reinterpret_cast<std::uintptr_t>(input.data()) |
       reinterpret_cast<std::uintptr_t>(out.data())) % alignof(Pack)) return false;
  const auto pitch = [](const Tensor &t) -> std::uint64_t {
    if (t.ndim() == 2 && t.stride(1) == 1 && t.stride(0) > 0) return t.stride(0);
    return t.IsContiguous() ? t.size(-1) : 0;
  };
  const auto ip = pitch(input), op = pitch(out);
  const auto limit = std::numeric_limits<unsigned>::max() / count;
  if (ip < input.size(-1) || op < width || ip % 4 || op % 4 || ip > limit || op > limit)
    return false;

  constexpr unsigned threads = 256;
  const unsigned packs = width / 4;
  const dim3 grid((packs + threads - 1) / threads, count);
  rows<Staged><<<grid, threads, 0, stream>>>(
      static_cast<const Pack *>(input.data()), static_cast<Pack *>(const_cast<void *>(out.data())),
      packs, ip / 4, op / 4);
  return true;
}

} // namespace packed_silu
} // namespace infini::ops::hygon
