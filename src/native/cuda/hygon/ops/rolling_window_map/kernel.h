#pragma once
#include "base/rolling_window_map.h"
#include "native/cuda/hygon/ops/rolling_window_map/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"
namespace infini::ops {
template <>
class Operator<RollingWindowMap, Device::Type::kHygon>
    : public RollingWindowMap {
 public:
  using RollingWindowMap::RollingWindowMap;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor runs, int64_t capacity, Tensor indices,
                  Tensor history, Tensor commits, Tensor slots,
                  Tensor positions) const override {
    int n = runs.size(0) + indices.size(0);
    if (!n) return;
    int threads = indices.size(2) <= 64    ? 64
                  : indices.size(2) <= 128 ? 128
                                           : 256;
    rolling_window::
        Expand<<<n, threads, 0, static_cast<cudaStream_t>(stream_)>>>(
            static_cast<const int*>(runs.data()), runs.size(0), indices.size(0),
            indices.size(2), capacity, static_cast<int*>(indices.data()),
            static_cast<int*>(history.data()),
            static_cast<int*>(commits.data()), static_cast<int*>(slots.data()),
            static_cast<int*>(positions.data()));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("RollingWindowMap launch failed");
  }
};
}  // namespace infini::ops
