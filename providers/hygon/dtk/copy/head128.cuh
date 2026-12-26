#pragma once

#include "../../../common/copy/inline_layout.h"
#include <infini/ops/contracts/copy.h>

#include <cstdint>

namespace infini::ops::hygon {

// One group of 16 lanes moves a whole 128-element BF16 head as raw bits.
// Enumerate packets in token-major order. The head count is a power of two,
// so the opposite offset needs no variable division, even for odd lengths.
template <unsigned Heads>
__global__ void copy_head128(uint4 *__restrict__ out, const uint4 *__restrict__ input,
                             unsigned tokens, bool to_token_major) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= tokens * Heads * 16) return;
  const unsigned token = i / (Heads * 16);
  const unsigned head = (i / 16) % Heads;
  const unsigned j = (head * tokens + token) * 16 + i % 16;
  out[to_token_major ? i : j] = input[to_token_major ? j : i];
}

inline bool launch_head128(const movement::InlineCopyLayout &layout, cudaStream_t stream,
                           const contracts::Copy::Args &args) {
  if (layout.rank != 3 || layout.shape[2] != 128 || layout.src[2] != 1 || layout.dst[2] != 1 ||
      args.input.dtype() != DataType::kBFloat16 || args.out.ndim() != 4 ||
      args.out.size(0) != 1 || args.input.shape() != args.out.shape())
    return false;
  const unsigned h = layout.shape[0] <= 32 ? 0 : 1;
  const unsigned heads = layout.shape[h], tokens = layout.shape[1 - h];
  if ((heads != 8 && heads != 32) || tokens < 256 || tokens > 768) return false;

  // Only dense BTHD <-> BHTD. Neither padding nor a broadcast is a head.
  const auto token_major = [&](const auto &s) { return s[h] == 128 && s[1 - h] == heads * 128; };
  const auto head_major = [&](const auto &s) { return s[h] == tokens * 128 && s[1 - h] == 128; };
  const bool forward = head_major(layout.src) && token_major(layout.dst);
  if (!forward && !(token_major(layout.src) && head_major(layout.dst))) return false;
  const auto *src = args.input.data();
  auto *dst = const_cast<void *>(args.out.data());
  if ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) % 16)
    return false;

  const unsigned blocks = (tokens * heads * 16 + 255) / 256;
  if (heads == 8)
    copy_head128<8><<<blocks, 256, 0, stream>>>(static_cast<uint4 *>(dst),
                                               static_cast<const uint4 *>(src), tokens, forward);
  else
    copy_head128<32><<<blocks, 256, 0, stream>>>(static_cast<uint4 *>(dst),
                                                static_cast<const uint4 *>(src), tokens, forward);
  return true;
}

} // namespace infini::ops::hygon
