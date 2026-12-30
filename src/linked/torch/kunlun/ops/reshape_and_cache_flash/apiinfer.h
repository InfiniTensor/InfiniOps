#ifndef INFINI_OPS_LINKED_TORCH_KUNLUN_OPS_RESHAPE_AND_CACHE_FLASH_APIINFER_H_
#define INFINI_OPS_LINKED_TORCH_KUNLUN_OPS_RESHAPE_AND_CACHE_FLASH_APIINFER_H_

#include <string>

#include "base/reshape_and_cache_flash.h"

namespace infini::ops {

template <>
class Operator<ReshapeAndCacheFlash, Device::Type::kKunlun, 16>
    : public ReshapeAndCacheFlash {
 public:
  static constexpr bool kLinkedProvider = true;

  using ReshapeAndCacheFlash::ReshapeAndCacheFlash;

  bool capture_safe() const override;
  static bool supports(const Tensor& key, const Tensor& value,
                       const Tensor& slots, const Tensor& k_scale,
                       const Tensor& v_scale, const std::string& mode,
                       const Tensor& key_cache, const Tensor& value_cache);
  void operator()(const Tensor key, const Tensor value, const Tensor slots,
                  const Tensor k_scale, const Tensor v_scale,
                  const std::string kv_cache_dtype, Tensor key_cache,
                  Tensor value_cache) const override;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_LINKED_TORCH_KUNLUN_OPS_RESHAPE_AND_CACHE_FLASH_APIINFER_H_
