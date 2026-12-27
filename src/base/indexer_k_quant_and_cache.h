#ifndef INFINI_OPS_BASE_INDEXER_K_QUANT_AND_CACHE_H_
#define INFINI_OPS_BASE_INDEXER_K_QUANT_AND_CACHE_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// DSA indexer: block-quantize the indexer keys and append them to the indexer
// cache.
class IndexerKQuantAndCache : public Operator<IndexerKQuantAndCache> {
 public:
  IndexerKQuantAndCache(const Tensor k, Tensor kv_cache,
                        const Tensor slot_mapping,
                        const int64_t quant_block_size,
                        const std::string scale_fmt)
      : k_metadata_{k},
        kv_cache_metadata_{kv_cache},
        slot_mapping_metadata_{slot_mapping},
        quant_block_size_{quant_block_size},
        scale_fmt_{scale_fmt},
        device_index_{k.device().index()} {
    Validate(k, kv_cache, slot_mapping, quant_block_size, scale_fmt);
  }

  virtual void operator()(const Tensor k, Tensor kv_cache,
                          const Tensor slot_mapping,
                          const int64_t quant_block_size,
                          const std::string scale_fmt) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor k, Tensor kv_cache,
                            const Tensor slot_mapping,
                            const int64_t quant_block_size,
                            const std::string scale_fmt) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(k_metadata_, k) &&
           same_metadata(kv_cache_metadata_, kv_cache) &&
           same_metadata(slot_mapping_metadata_, slot_mapping) &&
           quant_block_size == quant_block_size_ && scale_fmt == scale_fmt_ &&
           "`IndexerKQuantAndCache` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor k_metadata_;
  Tensor kv_cache_metadata_;
  const Tensor slot_mapping_metadata_;
  const int64_t quant_block_size_{};
  std::string scale_fmt_;

 private:
  void Validate(const Tensor k, Tensor kv_cache, const Tensor slot_mapping,
                const int64_t quant_block_size,
                const std::string scale_fmt) const {
    assert((kv_cache.device() == k.device() &&
            slot_mapping.device() == k.device()) &&
           "`IndexerKQuantAndCache` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_INDEXER_K_QUANT_AND_CACHE_H_
