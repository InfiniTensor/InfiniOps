#ifndef INFINI_OPS_MOORE_RESHAPE_AND_CACHE_FLASH_KERNEL_H_
#define INFINI_OPS_MOORE_RESHAPE_AND_CACHE_FLASH_KERNEL_H_

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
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
  using ReshapeAndCacheFlash::supports;
  static bool supports(const Config& cfg, const Tensor& k, const Tensor& v,
                       const Tensor& slots, const Tensor& ks, const Tensor& vs,
                       const std::string& mode, const Tensor& kc,
                       const Tensor& vc) {
    if (!ReshapeAndCacheFlash::supports(k, v, slots, ks, vs, mode, kc, vc))
      return false;
    if (!cfg.requires_config_aware_provider()) return true;
    return dynamic_cast<const internal::PackedKvWriteConfig*>(&cfg) &&
           cfg.implementation_index() == 0 &&
           kc.dtype() == DataType::kBFloat16 && kc.size(0) > 1 &&
           kc.size(0) <= 1025 && kc.size(1) == 256 && kc.size(2) == 8 &&
           kc.size(3) == 128 && kc.IsContiguous() && vc.IsContiguous() &&
           k.stride(0) % 8 == 0 && v.stride(0) % 8 == 0 && k.stride(1) == 128 &&
           v.stride(1) == 128 && slots.dtype() == DataType::kInt64;
  }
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
      if (dynamic_cast<const internal::PackedKvWriteConfig*>(
              config_ptr_.get())) {
        const int pages = key_cache.size(0) - 1;
        if (pages < 1 || pages > 1024 || block_size_ != 256 ||
            static_cast<uint4*>(value_cache.data()) !=
                static_cast<uint4*>(key_cache.data()) + (pages + 1) * 32768)
          throw std::runtime_error("Invalid private cache memory");
        PrivateWrite(
            key_cache.data(),
            static_cast<unsigned char*>(value_cache.data()) + pages * 524288,
            key.data(), value.data(), static_cast<const int64_t*>(slots.data()),
            key_token_stride_ / 8, value_token_stride_ / 8, num_tokens_,
            static_cast<musaStream_t>(stream_));
        return;
      }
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
    if (dynamic_cast<const internal::PackedKvWriteConfig*>(config_ptr_.get()))
      throw std::runtime_error("Private cache cannot use generic writer");
    CudaReshapeAndCacheFlash<Runtime<Device::Type::kMoore>, 128>::operator()(
        key, value, slots, k_scale, v_scale, mode, key_cache, value_cache);
  }
};

}  // namespace infini::ops

#endif
