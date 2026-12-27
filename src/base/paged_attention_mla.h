#ifndef INFINI_OPS_BASE_PAGED_ATTENTION_MLA_H_
#define INFINI_OPS_BASE_PAGED_ATTENTION_MLA_H_

#include <cstdint>

#include "operator.h"

namespace infini::ops {

// Dense MLA paged attention over the compressed FP8 DS MLA cache, ported from
// the legacy InfiniCore paged_attention_mla operator.
class PagedAttentionMla : public Operator<PagedAttentionMla> {
 public:
  PagedAttentionMla(const Tensor output, const Tensor query,
                    const Tensor kv_cache, const double scale,
                    const Tensor block_tables, const Tensor context_lens,
                    const int64_t max_context_len, const Tensor softmax_lse)
      : output_metadata_{output},
        query_metadata_{query},
        kv_cache_metadata_{kv_cache},
        block_tables_metadata_{block_tables},
        context_lens_metadata_{context_lens},
        softmax_lse_metadata_{softmax_lse},
        scale_{scale},
        max_context_len_{max_context_len},
        device_index_{query.device().index()} {}

  virtual void operator()(const Tensor output, const Tensor query,
                          const Tensor kv_cache, const double scale,
                          const Tensor block_tables, const Tensor context_lens,
                          const int64_t max_context_len,
                          const Tensor softmax_lse) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor output, const Tensor query,
                            const Tensor kv_cache, const double scale,
                            const Tensor block_tables,
                            const Tensor context_lens,
                            const int64_t max_context_len,
                            const Tensor softmax_lse) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(output_metadata_, output) &&
           same_metadata(query_metadata_, query) &&
           same_metadata(kv_cache_metadata_, kv_cache) &&
           same_metadata(block_tables_metadata_, block_tables) &&
           same_metadata(context_lens_metadata_, context_lens) &&
           same_metadata(softmax_lse_metadata_, softmax_lse) &&
           scale == scale_ && max_context_len == max_context_len_ &&
           "`PagedAttentionMla` call metadata must match descriptor");
  }

  int device_index_{0};
  const Tensor output_metadata_;
  const Tensor query_metadata_;
  const Tensor kv_cache_metadata_;
  const Tensor block_tables_metadata_;
  const Tensor context_lens_metadata_;
  const Tensor softmax_lse_metadata_;
  const double scale_{};
  const int64_t max_context_len_{};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_PAGED_ATTENTION_MLA_H_
