#pragma once

#include <infini/ops/contracts/foreach_addcdiv_scalar.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
constexpr unsigned kRowCapacity = 64, kRowThreads = 256;

// One grid row per non-empty tensor. Bound the width to keep small rows
// inexpensive in a mixed batch. Entries can alias exactly within a row.
struct AddcdivRows {
  float *x[kRowCapacity]{};
  const float *y[kRowCapacity]{}, *z[kRowCapacity]{};
  std::uint32_t size[kRowCapacity]{};
};
static_assert(sizeof(AddcdivRows) < 4096);

template<bool Packed>
__global__ void addcdiv_rows(AddcdivRows rows, float alpha) {
  const auto row = blockIdx.y;
  auto *x = rows.x[row];
  auto *y = rows.y[row];
  auto *z = rows.z[row];
  const std::uint64_t n = rows.size[row];
  const std::uint64_t step = gridDim.x * blockDim.x;
  for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < (Packed ? n / 2 : n); i += step) {
    if constexpr (Packed) {
      alignas(8) float a[2], b[2], c[2];
      __builtin_memcpy(a, __builtin_assume_aligned(x + 2 * i, 8), 8);
      __builtin_memcpy(b, __builtin_assume_aligned(y + 2 * i, 8), 8);
      __builtin_memcpy(c, __builtin_assume_aligned(z + 2 * i, 8), 8);
#pragma unroll
      for (unsigned j = 0; j < 2; ++j)
        a[j] = fmaf(alpha, b[j] / c[j], a[j]);
      __builtin_memcpy(__builtin_assume_aligned(x + 2 * i, 8), a, 8);
    } else {
      x[i] = fmaf(alpha, y[i] / z[i], x[i]);
    }
  }
}

using DivContract = contracts::ForeachAddcdivScalar;
class AddcdivPlan final : public sdk::Implementation<DivContract> {
 public:
  bool capture_safe() const override { return false; }
  void execute(const Context &context, const DivContract::Args &args,
               const DivContract::Attrs &attrs) override {
    auto stream = static_cast<cudaStream_t>(context.stream);
    const auto alpha = static_cast<float>(attrs.alpha);
    for (std::size_t i = 0; i < args.self.size();) {
      AddcdivRows rows;
      unsigned count = 0, longest = 0;
      std::uint64_t total = 0;
      std::uintptr_t alignment = 0;
      for (; i < args.self.size() && count < kRowCapacity; ++i) {
        const auto n = static_cast<std::uint32_t>(args.self[i].numel());
        if (!n) continue;
        rows.x[count] = static_cast<float *>(const_cast<void *>(args.self[i].data()));
        rows.y[count] = static_cast<const float *>(args.other[i].data());
        rows.z[count] = static_cast<const float *>(args.third[i].data());
        rows.size[count] = n;
        alignment |= reinterpret_cast<std::uintptr_t>(rows.x[count]) |
                     reinterpret_cast<std::uintptr_t>(rows.y[count]) |
                     reinterpret_cast<std::uintptr_t>(rows.z[count]) |
                     std::uintptr_t(n) * sizeof(float);
        longest = std::max(longest, n);
        total += n;
        ++count;
      }
      if (!count) break;
      const bool packed = !(alignment & 7);
      // The mean bounds wasted CTAs for uneven lists. A long row grid-strides
      // independently, with 64-bit increments even at the uint32_t limit.
      const auto tile = kRowThreads * (packed ? 2 : 1);
      // Limit the number of idle blocks on very short rows in a mixed batch.
      const unsigned cap = std::uint64_t(longest) * count > 3 * total ? 1024 : 32768;
      const unsigned width = std::min<std::uint64_t>(cap, 1 + (total - 1) / (tile * count));
      const dim3 grid(width, count);
      if (packed)
        addcdiv_rows<true><<<grid, kRowThreads, 0, stream>>>(rows, alpha);
      else
        addcdiv_rows<false><<<grid, kRowThreads, 0, stream>>>(rows, alpha);
      const auto status = cudaGetLastError();
      if (status != cudaSuccess)
        throw std::runtime_error(std::string("Hygon Addcdiv launch: ") + cudaGetErrorString(status));
    }
  }
};
} // namespace
