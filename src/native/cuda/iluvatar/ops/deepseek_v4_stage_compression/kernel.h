#pragma once
#include <cuda_runtime.h>

#include "base/deepseek_v4_stage_compression.h"

namespace infini::ops {
namespace v4_stage {
static __global__ void StageRows(const uint4* x, const int* slots, uint4* cache,
                                 size_t capacity) {
  const int slot = slots[blockIdx.x];
  if (size_t(slot) >= capacity) return;
  for (int j = threadIdx.x; j < 512; j += blockDim.x)
    cache[size_t(slot) * 512 + j] = x[size_t(blockIdx.x) * 512 + j];
}

// In ordinary single-token decode the older half of a closing C4
// window was projected at the previous close. Its negative references
// already address the FP32 rings. Gather only the four new BF16 rows
// and commit their projections to those rings after pooling.
template <bool C4Tail = false>
static __global__ void GatherWindow(const uint4* x, const int* sources,
                                    const uint4* cache, uint4* group,
                                    int* remap, int* destinations, size_t rows,
                                    size_t capacity, const int* slots) {
  const size_t i = blockIdx.x;
  const size_t index = C4Tail ? (i / 4) * 8 + 4 + i % 4 : i;
  const int src = sources[index];
  const uint4* from = nullptr;
  if (size_t(src) < rows) from = x + size_t(src) * 512;
  if (src < -1 && size_t(-2LL - src) < capacity)
    from = cache + size_t(-2LL - src) * 512;
  if (!threadIdx.x) {
    remap[index] = from ? int(i) : -1;
    if constexpr (C4Tail) {
      remap[index - 4] = sources[index - 4];
      destinations[i] = from ? (src >= 0 ? slots[src] : int(-2LL - src)) : -1;
    } else {
      destinations[i] = -1;
    }
  }
  for (int j = threadIdx.x; j < 512; j += blockDim.x)
    group[i * 512 + j] = from ? from[j] : make_uint4(0, 0, 0, 0);
}
}  // namespace v4_stage

template <>
class Operator<DeepseekV4StageCompression, Device::Type::kIluvatar>
    : public DeepseekV4StageCompression {
 public:
  using DeepseekV4StageCompression::DeepseekV4StageCompression;
  static bool supports(Tensor input, Tensor slots, Tensor sources, Tensor cache,
                       Tensor group, Tensor remap, Tensor destinations) {
    if (input.device().type() != Device::Type::kIluvatar || input.ndim() != 2 ||
        !input.size(0) || input.size(0) > 65536 || input.size(1) != 4096 ||
        input.dtype() != DataType::kBFloat16 || cache.ndim() != 2 ||
        cache.size(1) != 4096 || !cache.size(0) ||
        cache.dtype() != input.dtype() ||
        slots.shape() != Tensor::Shape{input.size(0)} || sources.ndim() != 2 ||
        // Materialized windows can be a compact subset of input rows.
        // Staging still writes each live input to its unmodified ring slot.
        !sources.size(0) || sources.size(0) > input.size(0) ||
        (sources.size(1) != 8 && sources.size(1) != 128) || group.ndim() != 2 ||
        group.size(1) != 4096 || group.dtype() != input.dtype() ||
        (group.size(0) && group.size(0) != sources.numel() &&
         !(sources.size(1) == 8 && sources.size(0) == input.size(0) &&
           group.size(0) == sources.size(0) * 4)) ||
        remap.shape() !=
            Tensor::Shape{group.size(0) ? sources.size(0) : size_t(0),
                          sources.size(1)} ||
        destinations.shape() != Tensor::Shape{group.size(0)})
      return false;
    for (auto t : {slots, sources, remap, destinations})
      if (t.dtype() != DataType::kInt32) return false;
    for (auto t : {input, slots, sources, cache, group, remap, destinations})
      if (!t.IsContiguous() || t.device() != input.device()) return false;
    for (auto t : {input, cache, group})
      if (reinterpret_cast<uintptr_t>(t.data()) % 16) return false;
    return true;
  }
  bool capture_safe() const override { return true; }
  void operator()(Tensor input, Tensor slots, Tensor sources, Tensor cache,
                  Tensor group, Tensor remap,
                  Tensor destinations) const override {
    if (!supports(input, slots, sources, cache, group, remap, destinations))
      throw std::invalid_argument("Invalid V4 compressor staging tensors");
    auto stream = static_cast<cudaStream_t>(stream_);
    auto* x = static_cast<const uint4*>(input.data());
    auto* buffer = static_cast<uint4*>(cache.data());
    // Read the previous window before committing the new ring slots.
    if (group.size(0) && group.size(0) != sources.numel()) {
      v4_stage::GatherWindow<true><<<group.size(0), 128, 0, stream>>>(
          x, static_cast<const int*>(sources.data()), buffer,
          static_cast<uint4*>(group.data()), static_cast<int*>(remap.data()),
          static_cast<int*>(destinations.data()), input.size(0), cache.size(0),
          static_cast<const int*>(slots.data()));
    } else if (group.size(0))
      v4_stage::GatherWindow<false><<<group.size(0), 128, 0, stream>>>(
          x, static_cast<const int*>(sources.data()), buffer,
          static_cast<uint4*>(group.data()), static_cast<int*>(remap.data()),
          static_cast<int*>(destinations.data()), input.size(0), cache.size(0),
          nullptr);
    v4_stage::StageRows<<<input.size(0), 128, 0, stream>>>(
        x, static_cast<const int*>(slots.data()), buffer, cache.size(0));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("CoreX V4 staging launch failed");
  }
};
}  // namespace infini::ops
