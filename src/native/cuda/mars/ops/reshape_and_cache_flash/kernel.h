#ifndef INFINI_OPS_MARS_RESHAPE_AND_CACHE_FLASH_KERNEL_H_
#define INFINI_OPS_MARS_RESHAPE_AND_CACHE_FLASH_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/reshape_and_cache_flash/kernel.h"

namespace infini::ops::mars_cache_detail {

// Single-wavefront (64-thread) vectorized uint4/uint2 KV cache writer:
// Handles head_dim=256 (uint2, 1 load+store/lane) and head_dim=512 (uint4, 1
// load+store/lane) with zero loop and bitwise shift for power-of-2 block_size.
template <int kVecBytes>
__global__ void Wave64ReshapeAndCacheFlashVecKernel(
    std::byte* __restrict__ k_cache, std::byte* __restrict__ v_cache,
    const std::byte* __restrict__ k, const std::byte* __restrict__ v,
    const int64_t* __restrict__ slot_mapping, std::size_t row_bytes,
    std::size_t cache_block_size, int block_shift,
    std::ptrdiff_t k_src_stride_b, std::ptrdiff_t v_src_stride_b,
    std::ptrdiff_t k_src_head_stride_b, std::ptrdiff_t v_src_head_stride_b,
    std::ptrdiff_t k_cache_block_stride_b,
    std::ptrdiff_t v_cache_block_stride_b, std::ptrdiff_t k_cache_head_stride_b,
    std::ptrdiff_t v_cache_head_stride_b, std::ptrdiff_t k_cache_page_stride_b,
    std::ptrdiff_t v_cache_page_stride_b) {
  const auto head_idx = static_cast<std::size_t>(blockIdx.x);
  const auto token_idx = static_cast<std::size_t>(blockIdx.y);
  const int64_t slot = slot_mapping[token_idx];
  if (slot < 0) return;

  const auto u_slot = static_cast<std::size_t>(slot);
  const std::size_t phys_blk = (block_shift >= 0) ? (u_slot >> block_shift)
                                                  : (u_slot / cache_block_size);
  const std::size_t blk_off = (block_shift >= 0)
                                  ? (u_slot & (cache_block_size - 1))
                                  : (u_slot % cache_block_size);

  const std::byte* k_src =
      k + token_idx * k_src_stride_b + head_idx * k_src_head_stride_b;
  const std::byte* v_src =
      v + token_idx * v_src_stride_b + head_idx * v_src_head_stride_b;
  std::byte* k_dst = k_cache + phys_blk * k_cache_block_stride_b +
                     head_idx * k_cache_head_stride_b +
                     blk_off * k_cache_page_stride_b;
  std::byte* v_dst = v_cache + phys_blk * v_cache_block_stride_b +
                     head_idx * v_cache_head_stride_b +
                     blk_off * v_cache_page_stride_b;

  const std::size_t lane = static_cast<std::size_t>(threadIdx.x);
  if constexpr (kVecBytes == 16) {
    for (std::size_t off = lane * 16; off < row_bytes; off += 64 * 16) {
      *reinterpret_cast<uint4*>(k_dst + off) =
          *reinterpret_cast<const uint4*>(k_src + off);
      *reinterpret_cast<uint4*>(v_dst + off) =
          *reinterpret_cast<const uint4*>(v_src + off);
    }
  } else {
    for (std::size_t off = lane * 8; off < row_bytes; off += 64 * 8) {
      *reinterpret_cast<uint2*>(k_dst + off) =
          *reinterpret_cast<const uint2*>(k_src + off);
      *reinterpret_cast<uint2*>(v_dst + off) =
          *reinterpret_cast<const uint2*>(v_src + off);
    }
  }
}

}  // namespace infini::ops::mars_cache_detail

namespace infini::ops {

template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kMars>
    : public CudaReshapeAndCacheFlash<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }

  using CudaReshapeAndCacheFlash<
      Runtime<Device::Type::kMars>>::CudaReshapeAndCacheFlash;

  void operator()(const Tensor key, const Tensor value,
                  const Tensor slot_mapping, const Tensor k_scale,
                  const Tensor v_scale, const std::string kv_cache_dtype,
                  Tensor key_cache, Tensor value_cache) const override {
    if (num_tokens_ == 0) return;
    if (head_size_ == value_head_size_ && key.dtype() == value.dtype() &&
        (key.dtype() == DataType::kBFloat16 ||
         key.dtype() == DataType::kFloat16) &&
        key.stride(-1) == 1 && value.stride(-1) == 1 &&
        key_cache.stride(-1) == 1 && value_cache.stride(-1) == 1) {
      const std::size_t row_bytes = head_size_ * 2;
      const std::ptrdiff_t ks =
          static_cast<std::ptrdiff_t>(key_token_stride_) * 2;
      const std::ptrdiff_t vs =
          static_cast<std::ptrdiff_t>(value_token_stride_) * 2;
      const std::ptrdiff_t khs =
          static_cast<std::ptrdiff_t>(key_head_stride_) * 2;
      const std::ptrdiff_t vhs =
          static_cast<std::ptrdiff_t>(value_head_stride_) * 2;
      const std::ptrdiff_t kcbs =
          static_cast<std::ptrdiff_t>(key_cache_block_stride_) * 2;
      const std::ptrdiff_t vcbs =
          static_cast<std::ptrdiff_t>(value_cache_block_stride_) * 2;
      const std::ptrdiff_t kchs =
          static_cast<std::ptrdiff_t>(key_cache_head_stride_) * 2;
      const std::ptrdiff_t vchs =
          static_cast<std::ptrdiff_t>(value_cache_head_stride_) * 2;
      const std::ptrdiff_t kcps =
          static_cast<std::ptrdiff_t>(key_cache_page_stride_) * 2;
      const std::ptrdiff_t vcps =
          static_cast<std::ptrdiff_t>(value_cache_page_stride_) * 2;

      const bool ok16 =
          (row_bytes >= 1024 && (row_bytes & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(key.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(value.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(key_cache.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(value_cache.data()) & 15u) ==
           0u) &&
          ((ks & 15) == 0) && ((vs & 15) == 0) && ((khs & 15) == 0) &&
          ((vhs & 15) == 0) && ((kcbs & 15) == 0) && ((vcbs & 15) == 0) &&
          ((kchs & 15) == 0) && ((vchs & 15) == 0) && ((kcps & 15) == 0) &&
          ((vcps & 15) == 0);
      const bool ok8 =
          ((row_bytes & 7u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(key.data()) & 7u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(value.data()) & 7u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(key_cache.data()) & 7u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(value_cache.data()) & 7u) == 0u) &&
          ((ks & 7) == 0) && ((vs & 7) == 0) && ((khs & 7) == 0) &&
          ((vhs & 7) == 0) && ((kcbs & 7) == 0) && ((vcbs & 7) == 0) &&
          ((kchs & 7) == 0) && ((vchs & 7) == 0) && ((kcps & 7) == 0) &&
          ((vcps & 7) == 0);
      if (ok16 || ok8) {
        int block_shift = -1;
        if (block_size_ > 0 && (block_size_ & (block_size_ - 1)) == 0) {
          block_shift =
              __builtin_ctzll(static_cast<unsigned long long>(block_size_));
        }
        auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
            stream_ ? stream_ : nullptr);
        dim3 grid(static_cast<unsigned>(num_heads_),
                  static_cast<unsigned>(num_tokens_));
        auto* kc = reinterpret_cast<std::byte*>(key_cache.data());
        auto* vc = reinterpret_cast<std::byte*>(value_cache.data());
        const auto* kp = reinterpret_cast<const std::byte*>(key.data());
        const auto* vp = reinterpret_cast<const std::byte*>(value.data());
        const auto* sp = reinterpret_cast<const int64_t*>(slot_mapping.data());
        if (ok16) {
          mars_cache_detail::Wave64ReshapeAndCacheFlashVecKernel<16>
              <<<grid, 64, 0, stream>>>(
                  kc, vc, kp, vp, sp, row_bytes, block_size_, block_shift, ks,
                  vs, khs, vhs, kcbs, vcbs, kchs, vchs, kcps, vcps);
        } else {
          mars_cache_detail::Wave64ReshapeAndCacheFlashVecKernel<8>
              <<<grid, 64, 0, stream>>>(
                  kc, vc, kp, vp, sp, row_bytes, block_size_, block_shift, ks,
                  vs, khs, vhs, kcbs, vcbs, kchs, vchs, kcps, vcps);
        }
        return;
      }
    }
    CudaReshapeAndCacheFlash<Runtime<Device::Type::kMars>>::operator()(
        key, value, slot_mapping, k_scale, v_scale, kv_cache_dtype, key_cache,
        value_cache);
  }
};

}  // namespace infini::ops

#endif
