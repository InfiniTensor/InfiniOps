#ifndef INFINI_OPS_BASE_CONCAT_AND_CACHE_MLA_H_
#define INFINI_OPS_BASE_CONCAT_AND_CACHE_MLA_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// vLLM `concat_and_cache_mla`: append the compressed KV latent and PE key to
// the paged MLA cache.
class ConcatAndCacheMla : public Operator<ConcatAndCacheMla> {
 public:
  ConcatAndCacheMla(const Tensor kv_c, const Tensor k_pe, Tensor kv_cache,
                    const Tensor slot_mapping, const std::string kv_cache_dtype,
                    const Tensor scale)
      : kv_c_metadata_{kv_c},
        k_pe_metadata_{k_pe},
        kv_cache_metadata_{kv_cache},
        slot_mapping_metadata_{slot_mapping},
        scale_metadata_{scale},
        kv_cache_dtype_{kv_cache_dtype},
        device_index_{kv_c.device().index()} {
    Validate(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale);
  }

  virtual void operator()(const Tensor kv_c, const Tensor k_pe, Tensor kv_cache,
                          const Tensor slot_mapping,
                          const std::string kv_cache_dtype,
                          const Tensor scale) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor kv_c, const Tensor k_pe,
                            Tensor kv_cache, const Tensor slot_mapping,
                            const std::string kv_cache_dtype,
                            const Tensor scale) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(kv_c_metadata_, kv_c) &&
           same_metadata(k_pe_metadata_, k_pe) &&
           same_metadata(kv_cache_metadata_, kv_cache) &&
           same_metadata(slot_mapping_metadata_, slot_mapping) &&
           same_metadata(scale_metadata_, scale) &&
           kv_cache_dtype == kv_cache_dtype_ &&
           "`ConcatAndCacheMla` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor kv_c_metadata_;
  const Tensor k_pe_metadata_;
  Tensor kv_cache_metadata_;
  const Tensor slot_mapping_metadata_;
  const Tensor scale_metadata_;
  std::string kv_cache_dtype_;

 private:
  void Validate(const Tensor kv_c, const Tensor k_pe, Tensor kv_cache,
                const Tensor slot_mapping, const std::string kv_cache_dtype,
                const Tensor scale) const {
    assert((k_pe.device() == kv_c.device() &&
            kv_cache.device() == kv_c.device() &&
            slot_mapping.device() == kv_c.device() &&
            scale.device() == kv_c.device()) &&
           "`ConcatAndCacheMla` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_CONCAT_AND_CACHE_MLA_H_
