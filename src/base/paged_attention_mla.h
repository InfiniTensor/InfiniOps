#ifndef INFINI_OPS_BASE_PAGED_ATTENTION_MLA_H_
#define INFINI_OPS_BASE_PAGED_ATTENTION_MLA_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops{

// vLLM-style paged MLA decode attention over the compressed latent cache.
class PagedAttentionMla : public Operator<PagedAttentionMla> {
 public:
  PagedAttentionMla(const Tensor query, const Tensor kv_cache, const double scale, const Tensor block_tables, const Tensor context_lens, const int64_t max_context_len, const bool use_cuda_graph, const Tensor softmax_lse, Tensor out)
      : query_metadata_{query}, kv_cache_metadata_{kv_cache}, block_tables_metadata_{block_tables}, context_lens_metadata_{context_lens}, softmax_lse_metadata_{softmax_lse}, out_metadata_{out}, scale_{scale}, max_context_len_{max_context_len}, use_cuda_graph_{use_cuda_graph}, device_index_{query.device().index()} {
    Validate(query, kv_cache, scale, block_tables, context_lens, max_context_len, use_cuda_graph, softmax_lse, out);
  }

  virtual void operator()(const Tensor query, const Tensor kv_cache, const double scale, const Tensor block_tables, const Tensor context_lens, const int64_t max_context_len, const bool use_cuda_graph, const Tensor softmax_lse, Tensor out) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor query, const Tensor kv_cache, const double scale, const Tensor block_tables, const Tensor context_lens, const int64_t max_context_len, const bool use_cuda_graph, const Tensor softmax_lse, Tensor out) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(query_metadata_, query)
           && same_metadata(kv_cache_metadata_, kv_cache)
           && same_metadata(block_tables_metadata_, block_tables)
           && same_metadata(context_lens_metadata_, context_lens)
           && same_metadata(softmax_lse_metadata_, softmax_lse)
           && same_metadata(out_metadata_, out)
           && scale == scale_
           && max_context_len == max_context_len_
           && use_cuda_graph == use_cuda_graph_ &&
           "`PagedAttentionMla` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor query_metadata_;
  const Tensor kv_cache_metadata_;
  const Tensor block_tables_metadata_;
  const Tensor context_lens_metadata_;
  const Tensor softmax_lse_metadata_;
  Tensor out_metadata_;
  const double scale_{};
  const int64_t max_context_len_{};
  const bool use_cuda_graph_{};

 private:
  void Validate(const Tensor query, const Tensor kv_cache, const double scale, const Tensor block_tables, const Tensor context_lens, const int64_t max_context_len, const bool use_cuda_graph, const Tensor softmax_lse, Tensor out) const {
    assert((kv_cache.device() == query.device() && block_tables.device() == query.device() && context_lens.device() == query.device() && softmax_lse.device() == query.device() && out.device() == query.device()) &&
           "`PagedAttentionMla` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_PAGED_ATTENTION_MLA_H_
