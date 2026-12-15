#ifndef INFINI_OPS_ILUVATAR_FP8_MLA_RMSNORM_CACHE_KERNEL_H_
#define INFINI_OPS_ILUVATAR_FP8_MLA_RMSNORM_CACHE_KERNEL_H_

#include "base/fp8_mla_rmsnorm_cache.h"

namespace infini::ops {

template <>
class Operator<Fp8MlaRmsnormCache, Device::Type::kIluvatar, 0>
    : public Fp8MlaRmsnormCache {
 public:
  bool capture_safe() const override { return true; }
  using Fp8MlaRmsnormCache::Fp8MlaRmsnormCache;
  using Fp8MlaRmsnormCache::operator();

  void operator()(const Tensor compressed_kv, const Tensor norm_weight,
                  const Tensor rope, const Tensor slot_mapping,
                  const double eps, Tensor cache,
                  std::optional<Tensor> vendor_cache) const override;
};

}  // namespace infini::ops

#endif
