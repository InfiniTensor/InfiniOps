#ifndef INFINI_OPS_BASE_SPARSE_FLASH_MLA_H_
#define INFINI_OPS_BASE_SPARSE_FLASH_MLA_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// FlashMLA sparse attention over the selected top-k latent KV blocks
// (ixtriturbo `flash_mla_sparse_v2`).
class SparseFlashMla : public Operator<SparseFlashMla> {
 public:
  SparseFlashMla(const Tensor query, const Tensor kv_cache,
                 const Tensor indices, const Tensor topk_lens,
                 const double scale, std::optional<Tensor> attn_sink,
                 Tensor output)
      : query_metadata_{query},
        kv_cache_metadata_{kv_cache},
        indices_metadata_{indices},
        topk_lens_metadata_{topk_lens},
        attn_sink_metadata_{attn_sink},
        output_metadata_{output},
        scale_{scale},
        device_index_{query.device().index()} {
    Validate(query, kv_cache, indices, topk_lens, scale, attn_sink, output);
  }

  virtual void operator()(const Tensor query, const Tensor kv_cache,
                          const Tensor indices, const Tensor topk_lens,
                          const double scale, std::optional<Tensor> attn_sink,
                          Tensor output) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor query, const Tensor kv_cache,
                            const Tensor indices, const Tensor topk_lens,
                            const double scale, std::optional<Tensor> attn_sink,
                            Tensor output) const {
    const std::equal_to<Tensor> same_metadata;
    const auto same_optional = [&](const auto& lhs, const auto& rhs) {
      return lhs.has_value() == rhs.has_value() &&
             (!lhs || same_metadata(*lhs, *rhs));
    };
    assert(same_metadata(query_metadata_, query) &&
           same_metadata(kv_cache_metadata_, kv_cache) &&
           same_metadata(indices_metadata_, indices) &&
           same_metadata(topk_lens_metadata_, topk_lens) &&
           same_optional(attn_sink_metadata_, attn_sink) &&
           same_metadata(output_metadata_, output) && scale == scale_ &&
           "`SparseFlashMla` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor query_metadata_;
  const Tensor kv_cache_metadata_;
  const Tensor indices_metadata_;
  const Tensor topk_lens_metadata_;
  std::optional<Tensor> attn_sink_metadata_;
  Tensor output_metadata_;
  const double scale_{};

 private:
  void Validate(const Tensor query, const Tensor kv_cache, const Tensor indices,
                const Tensor topk_lens, const double scale,
                std::optional<Tensor> attn_sink, Tensor output) const {
    assert((kv_cache.device() == query.device() &&
            indices.device() == query.device() &&
            topk_lens.device() == query.device() &&
            (!attn_sink || attn_sink->device() == query.device()) &&
            output.device() == query.device()) &&
           "`SparseFlashMla` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_SPARSE_FLASH_MLA_H_
