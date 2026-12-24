#pragma once

#include "base/build_qsa_metadata.h"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {
namespace mars_qsa_metadata {
static __global__ void Build(const int* starts, const int* lengths,
                             const int* table, int block, int cols, int width,
                             int n, int* owners, int64_t* logical, int* visible,
                             int64_t* compressed, int64_t* slots,
                             int* state_table, int* work, int* pages) {
  const int64_t b = blockIdx.x;
  const int begin = starts[b], end = starts[b + 1];
  const int64_t past = int64_t(lengths[b]) - (int64_t(end) - begin);
  const int* row = table + b * cols;
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    pages[b * width + i] = row[i];
  if (threadIdx.x == 0)
    state_table[b] = past >= 0 && past / block < width ? row[past / block] : -1;
  if (begin < 0 || end > n || begin >= end) return;
  for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
    const int64_t p = past + i - begin;
    const bool valid = p >= 0 && p / block < width;
    const int64_t page = valid ? row[p / block] : -1;
    owners[i] = b;
    logical[i] = valid ? p : -1;
    visible[i] = valid ? (p + 1) / 4 : 0;
    compressed[i] = page >= 0 && p % 4 == 3
                        ? (page * block + p % block) / 4 : -1;
    slots[i] = page >= 0 ? page * 4 + p % 4 : -1;
    // One job for the initial partial group, then one per group boundary.
    const bool job = valid && (i == begin || p % 4 == 0);
    work[2 * i] = job ? static_cast<int>(b) : -1;
    work[2 * i + 1] = job ? static_cast<int>(p / 4 - past / 4) : -1;
  }
}
}  // namespace mars_qsa_metadata

template <>
class Operator<BuildQsaMetadata, Device::Type::kMars> : public BuildQsaMetadata {
 public:
  using BuildQsaMetadata::BuildQsaMetadata;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor starts, const Tensor lengths, const Tensor table,
                  int64_t block_size, Tensor owners, Tensor logical,
                  Tensor visible, Tensor compressed, Tensor state_slots,
                  Tensor state_table, Tensor work, Tensor pages) const override {
    auto stream = static_cast<hcStream_t>(stream_);
    mars_qsa_metadata::Build<<<lengths.numel(), 128, 0, stream>>>(
        static_cast<const int*>(starts.data()), static_cast<const int*>(lengths.data()),
        static_cast<const int*>(table.data()), block_size, table.size(1),
        pages.size(1), owners.numel(), static_cast<int*>(owners.data()),
        static_cast<int64_t*>(logical.data()), static_cast<int*>(visible.data()),
        static_cast<int64_t*>(compressed.data()), static_cast<int64_t*>(state_slots.data()),
        static_cast<int*>(state_table.data()), static_cast<int*>(work.data()),
        static_cast<int*>(pages.data()));
    if (hcGetLastError() != hcSuccess)
      INFINI_OPS_INVALID("build_qsa_metadata: Mars launch failed");
  }
};
}  // namespace infini::ops
