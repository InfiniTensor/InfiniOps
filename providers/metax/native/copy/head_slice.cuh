#pragma once

#include <infini/ops/contracts/copy.h>
#include <mcr/mc_runtime.h>

#include <cstdint>

namespace infini::ops::metax::head_slice {

// Eight BF16 words per transaction. A head spans nine such vectors.
struct alignas(16) Pack {
  std::uint16_t words[8];
};

template <unsigned Heads>
__global__ void copy_heads(Pack *__restrict__ dst, const Pack *__restrict__ src,
                           unsigned tokens) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr unsigned row = Heads * 9;
  if (i >= tokens * row) return;
  const unsigned token = i / row;
  const unsigned head = (i / 9) % Heads;
  dst[token * 144 + i % row] = src[(head * tokens + token) * 9 + i % 9];
}

// Read consecutive tokens, then drain the tile in channel order. The extra
// column pair skews successive rows in shared memory. All lanes reach the
// barrier, including the inactive vectors of the last token tile.
__global__ void transpose_heads(Pack *__restrict__ dst, const Pack *__restrict__ src,
                                unsigned tokens) {
  __shared__ std::uint16_t tile[72][66];
  const unsigned head = blockIdx.x % 8;
  const unsigned start = (blockIdx.x / 8) * 64;
  for (unsigned i = threadIdx.x; i < 72 * 8; i += blockDim.x) {
    const unsigned t = (i % 8) * 8;
    if (start + t < tokens) {
      const Pack pack = src[(head * 72 + i / 8) * (tokens / 8) + (start + t) / 8];
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) tile[i / 8][t + j] = pack.words[j];
    }
  }
  __syncthreads();
  for (unsigned i = threadIdx.x; i < 64 * 9; i += blockDim.x) {
    const unsigned t = i / 9;
    if (start + t < tokens) {
      Pack pack;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) pack.words[j] = tile[(i % 9) * 8 + j][t];
      dst[(start + t) * 144 + head * 9 + i % 9] = pack;
    }
  }
}

inline bool try_copy(const contracts::Copy::Args &args, mcStream_t stream) {
  const auto &x = args.input;
  const auto &y = args.out;
  if (y.dtype() != DataType::kBFloat16 || y.ndim() != 4 ||
      y.size(0) != 1 || (y.size(2) != 8 && y.size(2) != 16) || y.size(3) != 72 ||
      y.stride(1) != 1152 || y.stride(2) != 72 || y.stride(3) != 1 ||
      x.shape() != y.shape() || y.size(1) < 1024)
    return false;

  // The inline path caps the element count at UINT32_MAX. The largest destination
  // offset in Pack units is less than 144 * tokens. Plans may rebind addresses.
  const unsigned tokens = y.size(1);
  if (x.stride(2) != 72 * tokens ||
      (reinterpret_cast<std::uintptr_t>(x.data()) | reinterpret_cast<std::uintptr_t>(y.data())) %
          alignof(Pack))
    return false;
  auto *dst = static_cast<Pack *>(const_cast<void *>(y.data()));
  auto *src = static_cast<const Pack *>(x.data());
  if (y.size(2) == 16) {
    if (x.stride(1) != 72 || x.stride(3) != 1) return false;
    copy_heads<16><<<(tokens * 144 + 255) / 256, 256, 0, stream>>>(dst, src, tokens);
  } else if (x.stride(1) == 72 && x.stride(3) == 1)
    copy_heads<8><<<(tokens * 72 + 255) / 256, 256, 0, stream>>>(dst, src, tokens);
  else if (x.stride(1) == 1 && x.stride(3) == tokens && tokens % 8 == 0)
    transpose_heads<<<((tokens + 63) / 64) * 8, 256, 0, stream>>>(dst, src, tokens);
  else
    return false;
  return true;
}

} // namespace infini::ops::metax::head_slice
