#pragma once

#include <cstddef>
#include <cstdint>

namespace cambricon_cat {
struct RowSlice {
  const char* input;
  std::uint32_t bytes;
  std::uint32_t pitch;
};

// Pass all addresses by value so queued copies never borrow plan storage.
struct RowBatch {
  static constexpr int capacity = 60;
  RowSlice slices[capacity];
  std::size_t output_pitch;
  int count;
};
static_assert(sizeof(RowBatch) + sizeof(char*) <= 1024);
}  // namespace cambricon_cat
