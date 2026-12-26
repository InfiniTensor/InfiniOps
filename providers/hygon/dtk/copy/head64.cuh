#pragma once

#include "../../../common/copy/inline_layout.h"
#include <infini/ops/contracts/copy.h>

#include <cstdint>

namespace infini::ops::hygon {

// Enumerate the token-major destination in packets. Each head occupies
// exactly 128 bytes. The last odd token may fill only part of a block.
template <class Packet>
__global__ void copy_head64(Packet *__restrict__ out, const Packet *__restrict__ input,
                            unsigned tokens) {
  constexpr unsigned width = 128 / sizeof(Packet);
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens * 16 * width) return;
  const unsigned token = i / (16 * width), head = i / width % 16;
  out[i] = input[(head * tokens + token) * width + i % width];
}

template <class Packet>
inline void submit_head64(cudaStream_t stream, void *out, const void *input, unsigned tokens) {
  const unsigned blocks = (tokens * 16 * (128 / sizeof(Packet)) + 255) / 256;
  copy_head64<<<blocks, 256, 0, stream>>>(static_cast<Packet *>(out),
                                         static_cast<const Packet *>(input), tokens);
}


// A common non-zero residue leaves seven complete packets and eight
// individual BF16s. Give each lane one of those eight disjoint edges.
__global__ void copy_head64_edges(std::uint16_t *__restrict__ out,
                                  const std::uint16_t *__restrict__ input,
                                  unsigned tokens, unsigned prefix) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens * 128) return;
  const unsigned token = i / 128, head = i / 8 % 16, lane = i % 8;
  input += (head * tokens + token) * 64;
  out += (token * 16 + head) * 64;
  if (lane < 7)
    reinterpret_cast<uint4 *>(out + prefix)[lane] =
        reinterpret_cast<const uint4 *>(input + prefix)[lane];
  const unsigned edge = lane < prefix ? lane : 56 + lane;
  out[edge] = input[edge];
}

inline bool launch_head64(const movement::InlineCopyLayout &layout, cudaStream_t stream,
                          const contracts::Copy::Args &args) {
  if (layout.rank != 3 || layout.shape[2] != 64 || layout.shape[1] != 16 ||
      args.input.dtype() != DataType::kBFloat16 || args.out.ndim() != 4 ||
      args.out.size(0) != 1 || args.input.shape() != args.out.shape())
    return false;
  const unsigned tokens = layout.shape[0];
  if (tokens < 1024 || tokens > 2048 || layout.src[0] != 64 ||
      layout.src[1] != tokens * 64 || layout.src[2] != 1 ||
      layout.dst[0] != 1024 || layout.dst[1] != 64 || layout.dst[2] != 1)
    return false;
  const auto *src = args.input.data();
  auto *dst = const_cast<void *>(args.out.data());
  const auto bits = reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst);
  if (bits % 16 == 0) submit_head64<uint4>(stream, dst, src, tokens);
  else if ((reinterpret_cast<std::uintptr_t>(src) ^ reinterpret_cast<std::uintptr_t>(dst)) % 16 == 0) {
    const unsigned prefix = 8 - bits % 16 / 2;
    copy_head64_edges<<<(tokens + 1) / 2, 256, 0, stream>>>(
        static_cast<std::uint16_t *>(dst), static_cast<const std::uint16_t *>(src), tokens, prefix);
  } else if (bits % 8 == 0) submit_head64<uint2>(stream, dst, src, tokens);
  else if (bits % 4 == 0) submit_head64<std::uint32_t>(stream, dst, src, tokens);
  else return false;
  return true;
}
} // namespace infini::ops::hygon
