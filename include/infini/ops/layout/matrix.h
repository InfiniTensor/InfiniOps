#pragma once

#include <cstdint>
#include <limits>

namespace infini::ops::layout {
// Non-owning physical descriptors. Logical dimensions can be reconstructed
// without reading tensor data or confusing a blocked shape with a stride.
struct ColumnMajorTiles {
  std::uint64_t columns, rows, height, width;

  bool describes(std::uint64_t m, std::uint64_t n) const noexcept {
    return m && n && height && width && m % height == 0 && n % width == 0 &&
           rows == m / height && columns == n / width;
  }
};

struct SparseMatrix {
  std::uint64_t rows, columns, entries;

  bool valid() const noexcept {
    constexpr auto limit = std::numeric_limits<std::int64_t>::max();
    return rows && columns && rows < limit && columns <= limit && entries <= limit &&
           rows <= limit / columns;
  }

  bool coo(std::uint64_t axes, std::uint64_t count) const noexcept {
    return valid() && axes == 2 && count == entries;
  }

  bool csr(std::uint64_t offsets, std::uint64_t count) const noexcept {
    return valid() && offsets == rows + 1 && count == entries;
  }
};
} // namespace infini::ops::layout
