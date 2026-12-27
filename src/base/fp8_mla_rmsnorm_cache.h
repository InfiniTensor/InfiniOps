#ifndef INFINI_OPS_BASE_FP8_MLA_RMSNORM_CACHE_H_
#define INFINI_OPS_BASE_FP8_MLA_RMSNORM_CACHE_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// RMSNorm + FP8 cache write for the MLA latent: normalized 512-wide
//   latent is quantized per 128-group into E4M3 with fp32 scales, and the
//   64-wide bf16 RoPE part is appended: one 656-byte cache entry per slot.
//   Optionally also writes the bf16 vendor shadow `[512 + 64]` used by the
//   vendor sparse FlashMLA kernel.
class Fp8MlaRmsnormCache : public Operator<Fp8MlaRmsnormCache> {
 public:
  Fp8MlaRmsnormCache(const Tensor compressed_kv, const Tensor norm_weight,
                     const Tensor rope, const Tensor slot_mapping,
                     const double eps, Tensor cache,
                     std::optional<Tensor> vendor_cache)
      : compressed_kv_metadata_{compressed_kv},
        norm_weight_metadata_{norm_weight},
        rope_metadata_{rope},
        slot_mapping_metadata_{slot_mapping},
        eps_{eps},
        cache_metadata_{cache},
        vendor_cache_metadata_{vendor_cache},
        device_index_{compressed_kv.device().index()} {
    Validate(compressed_kv, norm_weight, rope, slot_mapping, eps, cache,
             vendor_cache);
  }

  virtual void operator()(const Tensor compressed_kv, const Tensor norm_weight,
                          const Tensor rope, const Tensor slot_mapping,
                          const double eps, Tensor cache,
                          std::optional<Tensor> vendor_cache) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor compressed_kv,
                            const Tensor norm_weight, const Tensor rope,
                            const Tensor slot_mapping, const double eps,
                            Tensor cache,
                            std::optional<Tensor> vendor_cache) const {
    const std::equal_to<Tensor> same_metadata;
    const auto same_optional = [&](const auto& lhs, const auto& rhs) {
      return lhs.has_value() == rhs.has_value() &&
             (!lhs || same_metadata(*lhs, *rhs));
    };
    assert(same_metadata(compressed_kv_metadata_, compressed_kv) &&
           same_metadata(norm_weight_metadata_, norm_weight) &&
           same_metadata(rope_metadata_, rope) &&
           same_metadata(slot_mapping_metadata_, slot_mapping) &&
           same_metadata(cache_metadata_, cache) &&
           same_optional(vendor_cache_metadata_, vendor_cache) && eps == eps_ &&
           "`Fp8MlaRmsnormCache` call metadata must match descriptor");
  }

  static constexpr size_t kLatentDim = 512;
  static constexpr size_t kRopeDim = 64;
  static constexpr size_t kCacheStride = 656;
  static constexpr size_t kVendorCacheStride = 576;
  int device_index_{0};

  const Tensor compressed_kv_metadata_;
  const Tensor norm_weight_metadata_;
  const Tensor rope_metadata_;
  const Tensor slot_mapping_metadata_;
  const double eps_{};
  Tensor cache_metadata_;
  std::optional<Tensor> vendor_cache_metadata_;

 private:
  void Validate(const Tensor compressed_kv, const Tensor norm_weight,
                const Tensor rope, const Tensor slot_mapping, const double eps,
                Tensor cache, std::optional<Tensor> vendor_cache) const {
    assert(compressed_kv.ndim() == 2 && compressed_kv.size(1) == kLatentDim &&
           compressed_kv.dtype() == DataType::kBFloat16 &&
           compressed_kv.stride(1) == 1 &&
           compressed_kv.stride(0) >= static_cast<int64_t>(kLatentDim) &&
           "Fp8MlaRmsnormCache requires row-contiguous bf16 compressed_kv "
           "[tokens, 512]");
    assert(norm_weight.numel() == kLatentDim &&
           norm_weight.dtype() == DataType::kBFloat16 &&
           norm_weight.IsContiguous() &&
           "Fp8MlaRmsnormCache requires bf16 norm_weight [512]");
    assert(rope.ndim() == 2 && rope.size(0) == compressed_kv.size(0) &&
           rope.size(1) == kRopeDim && rope.dtype() == DataType::kBFloat16 &&
           rope.stride(1) == 1 &&
           rope.stride(0) >= static_cast<int64_t>(kRopeDim) &&
           "Fp8MlaRmsnormCache requires row-contiguous bf16 rope [tokens, 64]");
    assert(slot_mapping.numel() == compressed_kv.size(0) &&
           slot_mapping.dtype() == DataType::kInt64 &&
           slot_mapping.IsContiguous() &&
           "Fp8MlaRmsnormCache requires int64 slot_mapping [tokens]");
    assert(cache.ndim() == 3 && cache.dtype() == DataType::kUInt8 &&
           cache.IsContiguous() && cache.size(1) > 0 &&
           cache.size(2) == kCacheStride &&
           "Fp8MlaRmsnormCache requires uint8 cache [blocks, block_size, 656]");
    assert(eps > 0.0 && "Fp8MlaRmsnormCache requires positive eps");
    if (vendor_cache) {
      assert(vendor_cache->ndim() == 3 &&
             vendor_cache->dtype() == DataType::kBFloat16 &&
             vendor_cache->IsContiguous() &&
             vendor_cache->size(0) == cache.size(0) &&
             vendor_cache->size(1) == cache.size(1) &&
             vendor_cache->size(2) == kVendorCacheStride &&
             "Fp8MlaRmsnormCache requires bf16 vendor_cache [blocks, "
             "block_size, 576]");
    }
    assert(
        (norm_weight.device() == compressed_kv.device() &&
         rope.device() == compressed_kv.device() &&
         slot_mapping.device() == compressed_kv.device() &&
         cache.device() == compressed_kv.device() &&
         (!vendor_cache || vendor_cache->device() == compressed_kv.device())) &&
        "`Fp8MlaRmsnormCache` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif
