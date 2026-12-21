#pragma once
#include <algorithm>

#include "base/sparse_gather_map.h"
#include "native/cuda/hygon/ops/sparse_gather_map/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<SparseGatherMap, Device::Type::kHygon> : public SparseGatherMap {
 public:
  using SparseGatherMap::SparseGatherMap;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor local, const Tensor selected, const Tensor pages,
                  const Tensor requests, const Tensor lengths,
                  int64_t page_size, int64_t pool_size, int64_t local_rows,
                  Tensor physical, Tensor joint) const override {
    if (!joint.numel()) return;
    sparse_gather_map::
        Map<<<std::min<size_t>(65535, (joint.numel() + 255) / 256), 256, 0,
              static_cast<cudaStream_t>(stream_)>>>(
            static_cast<const int*>(local.data()),
            static_cast<const int*>(selected.data()),
            static_cast<const int*>(pages.data()),
            static_cast<const int*>(requests.data()),
            static_cast<const int*>(lengths.data()), page_size, pool_size,
            local_rows, static_cast<int*>(physical.data()),
            static_cast<int*>(joint.data()), joint.numel(), local.size(2),
            selected.size(1), pages.size(0), pages.size(1));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("SparseGatherMap launch failed");
  }
};
}  // namespace infini::ops
