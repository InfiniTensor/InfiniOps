#pragma once

#include "../../../common/copy/rows.h"

#include <cstdint>

namespace infini::ops::hygon {

// Copy V1 already checked natural alignment. Work in BF16 elements. A common
// scalar prefix can align both ends on every row iff both the initial offsets
// and the pitches agree modulo the packet size. Recheck on each binding.
inline unsigned bf16_row_pack(movement::CopyRows layout, const void *input, const void *out) {
  // With only two 64K rows, launch latency dominates even at full alignment.
  // The provider has already bounded output numel to at most 2^32.
  if (layout.width < 65536 || layout.rows * layout.width < 262144 ||
      layout.src_pitch < layout.width || layout.dst_pitch < layout.width)
    return 0;
  const auto src = reinterpret_cast<std::uintptr_t>(input) / sizeof(std::uint16_t);
  const auto dst = reinterpret_cast<std::uintptr_t>(out) / sizeof(std::uint16_t);
  const auto mismatch = (src ^ dst) | (layout.src_pitch ^ layout.dst_pitch);
  if (mismatch % 8 == 0) return 8;
  if (mismatch % 4 == 0) return 4;
  if (mismatch % 2 == 0) return 2;
  return 0;
}

// One grid row per tensor row. Only the first few threads also copy the
// disjoint scalar edges. Never round a load into padding or the next row.
template <class Packet>
__global__ void copy_bf16_edges(std::uint16_t *__restrict__ dst,
                                const std::uint16_t *__restrict__ src,
                                movement::CopyRows layout) {
  constexpr auto pack = sizeof(Packet) / sizeof(std::uint16_t);
  src += blockIdx.y * layout.src_pitch;
  dst += blockIdx.y * layout.dst_pitch;
  const auto head = -(reinterpret_cast<std::uintptr_t>(src) / sizeof(std::uint16_t)) % pack;
  const auto count = (layout.width - head) / pack;
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    reinterpret_cast<Packet *>(dst + head)[i] = reinterpret_cast<const Packet *>(src + head)[i];
  if (i < head) dst[i] = src[i];
  const auto tail = head + count * pack + i;
  if (tail < layout.width) dst[tail] = src[tail];
}

} // namespace infini::ops::hygon
