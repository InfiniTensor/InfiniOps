#ifndef INFINI_OPS_MOORE_RESHAPE_AND_CACHE_FLASH_KERNEL_H_
#define INFINI_OPS_MOORE_RESHAPE_AND_CACHE_FLASH_KERNEL_H_

#include <cstdint>
#include <utility>

#include "kernel.cuh"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/reshape_and_cache_flash/kernel.h"

namespace infini::ops {

template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kMoore>
    : public CudaReshapeAndCacheFlash<Runtime<Device::Type::kMoore>, 128> {
 public:
  bool capture_safe() const override { return true; }
  using CudaReshapeAndCacheFlash<Runtime<Device::Type::kMoore>,
                                 128>::CudaReshapeAndCacheFlash;

  void operator()(const Tensor key, const Tensor value, const Tensor slots,
                  const Tensor k_scale, const Tensor v_scale,
                  const std::string mode, Tensor key_cache,
                  Tensor value_cache) const override {
    using namespace moore_reshape_and_cache_flash_detail;
    // A token consists of eight adjacent 128-element heads. The input may
    // be a slice of a fused QKV projection with a larger stride.
    if (num_tokens_ && num_tokens_ <= 65535 && dtype_ == DataType::kBFloat16 &&
        num_heads_ == 8 && head_size_ == 128 && value_head_size_ == 128 &&
        key_head_stride_ == 128 && value_head_stride_ == 128 &&
        key_token_stride_ % 8 == 0 && value_token_stride_ % 8 == 0 &&
        key_cache.IsContiguous() && value_cache.IsContiguous() &&
        ((reinterpret_cast<uintptr_t>(key.data()) |
          reinterpret_cast<uintptr_t>(value.data()) |
          reinterpret_cast<uintptr_t>(key_cache.data()) |
          reinterpret_cast<uintptr_t>(value_cache.data())) %
             alignof(uint4) ==
         0)) {
      CopyToken<<<dim3(kPacks / kThreads, num_tokens_), kThreads, 0,
                  static_cast<musaStream_t>(stream_)>>>(
          static_cast<uint4*>(key_cache.data()),
          static_cast<uint4*>(value_cache.data()),
          static_cast<const uint4*>(key.data()),
          static_cast<const uint4*>(value.data()),
          static_cast<const int64_t*>(slots.data()), key_token_stride_ / 8,
          value_token_stride_ / 8);
      return;
    }
    CudaReshapeAndCacheFlash<Runtime<Device::Type::kMoore>, 128>::operator()(
        key, value, slots, k_scale, v_scale, mode, key_cache, value_cache);
  }
};

}  // namespace infini::ops

#endif
